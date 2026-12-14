# Node catalog

The catalog describes the proposed Plan IR. Each entry gives the operator's inputs, output
properties and builder call. For how the current engine executes a plan, see
[From plan to pipelines](../part-5/01-from-plan-to-pipelines.md).

## Node index

The **Inputs** column gives each input's contract. **S** (streaming) means the node works batch by
batch; **B** (blocking) means it needs the complete input on its worker before it produces output.

| Node | Group | Inputs | Created by |
|---|---|---|---|
| [`Scan`](#scan) | leaf | none | `Relation::scan` |
| [`Input`](#input) | leaf | none | `Relation::input` |
| [`Values`](#values) | leaf | none | `Relation::values` |
| [`ExchangeSource`](#exchangesource) | port (leaf) | none | `Relation::exchange_source` |
| [`Output`](#output) | terminal | S | `Relation::output`, `Plan::from_root` |
| [`ExchangeSink`](#exchangesink) | port (terminal) | S | `Relation::exchange_sink` |
| [`ValueSink` / `ValueSource`](#valuesink-and-valuesource) | value port (terminal / leaf) | value | `RuntimeFilter::value_sink`, `RuntimeFilter::value_source` |
| [`Filter`](#filter) | relational | S | `Relation::filter` |
| [`Project`](#project) | relational | S | `Relation::project` |
| [`Aggregate`](#aggregate) | relational | S (single, partial), B per group (combine, final) | `aggregate`, `aggregate_sets`, `aggregate_partial`, `aggregate_partial_sets`, `aggregate_combine`, `aggregate_final` |
| [`Join`](#join) | relational | probe S, build B (+ value for a co-partitioned `mark` with a plain key pair) | `Relation::join` |
| [`Sort`](#sort) | relational | B | `Relation::sort` |
| [`TopN`](#topn) | relational | B | `Relation::top_n`, `Relation::top_n_per_key` |
| [`Limit`](#limit) | relational | S, or B when the input is sorted | `Relation::limit` |
| [`Window`](#window) | relational | B | `window_whole`, `window_ranking`, `window_running` |
| [`Union`](#union) | relational | k x S | `Relation::union_all` |
| [`Repeat`](#repeat) | relational | S | `Relation::repeat` |
| [`Choose`](#choose) | relational | k x S + value | `Relation::choose` |
| [`Exchange`](#exchange) | distribution | S | `Relation::exchange` |
| [`RuntimeFilterBuild`](#runtimefilterbuild) | runtime value | S | `Relation::build_runtime_filter` |
| [`RuntimeFilterApply`](#runtimefilterapply) | runtime value | S + value | `Relation::apply_runtime_filter` |
| [`ValueExchange`](#valueexchange) | runtime value | values | `RuntimeFilter::merge_to`, `Statistics::merge_to`, `Decision::merge_to`, `Assignment::merge_to` |
| [`Observe`](#observe) | runtime value | S | `Relation::observe` |
| [`ComputeBoundaries`](#computeboundaries) | runtime value | value | `Boundaries::from_sample` |
| [`Decide`](#decide) | runtime value | value | `Decision::threshold`, `Decision::partition_count` |
| [`AssignPartitions`](#assignpartitions) | runtime value | value | `Assignment::balanced` |

## Edges, facts and ids

### Edges

A plan is a directed acyclic graph with two kinds of edges.

- A **data edge** carries batches with a schema, followed by an end of stream (EOS) from each
  sender.
- A **value edge** carries one small runtime value per producing worker. A value has one of five
  kinds: `Filter`, `Statistics`, `Boundaries`, `Decision` or `Assignment`.

In text trees a data edge is the tree structure; a value edge is written `~> f1` on the producer
and `<~ f1` on the consumer. Mermaid diagrams draw plans and the port edges between them: data
edges solid, value edges dotted.

### Node facts

Every node carries:

- a `NodeId`;
- an output schema;
- a `Distribution` on a `WorkerSet` (see [Distributions](#distributions));
- an optional ordering, `sorted(keys)`, which holds *within each worker*;
- for each input, a contract: streaming (S), blocking per group, or blocking (B);
- a determinism class (`deterministic`, `per_execution` or `volatile`) and a side-effect class
  (`none`, `idempotent` or `effectful`).

Data-producing nodes declare these properties. Value producers instead declare their value kind,
scope and completion rules. See the
[node contract](extension-points.md#the-node-contract).

A relation exposes the schema, distribution and set through `schema()`, `distribution()` and
`workers()`, the subtree's classes through `determinism()` and `side_effects()`, and the node's
kind and data inputs through `kind()` and `children()` ([Node view](api-at-a-glance.md#node-view)).

### Ids

`Plan::create` assigns ids in post-order: children before parents, left before right. It skips
the ids that the plan's ports use. Identical canonical graphs yield identical ids within the same
IR version.

| Thing | Ids | Rule |
|---|---|---|
| Exchanges | `x1`, `x2`, ... | Post-order. |
| Filters | `f1`, `f2`, ... | Numbered per kind among value producers (`RuntimeFilterBuild`, `ValueExchange`). |
| Statistics | `s1`, `s2`, ... | Numbered per kind (`Observe`, `ValueExchange`). |
| Boundaries | `b1`, ... | Numbered per kind (`ComputeBoundaries`). |
| Decisions | `d1`, ... | Numbered per kind (`Decide`, `ValueExchange`). |
| Assignments | `a1`, ... | Numbered per kind (`AssignPartitions`, `ValueExchange`). |
| Merged values | next number | A merged value takes the next free number after its source: merging `f1` gives `f2`. |
| Ports | `x<n>`, `f<n>` | Chosen by the host with `ExchangeId::create(n)` and `ValueId::create(n)`. |

The host chooses a port's edge id, and both ends of the edge use it. Together with the host's
execution id it names the edge between two plans
([Edge identity](../part-2/04-ports-and-bindings.md#edge-identity)).

## Distributions

A `Distribution` says how a node's rows are spread over the workers of its set W. The validator
derives it for every node and checks it wherever a node depends on where its rows are.

| Distribution | Meaning |
|---|---|
| `single(W)` | All rows on the one worker of W. Requires \|W\| = 1. |
| `arbitrary(W)` | Rows are spread over W with no known rule. This is the bottom: it guarantees nothing. |
| `hashed(keys, sig)` | Each row is on the worker its keys hash to, under the partitioning signature `sig`. |
| `replicated(W)` | Every worker of W holds all rows. |
| `ranged(keys, b)` | Worker i holds the rows whose keys fall in interval i of the boundaries `b` (half-open; see [Exchange](#exchange)). |
| `decided(d, [..])` | One of several distributions, chosen at run time by the Decision `d`. |

**Meet.** Downstream checks treat `decided(d, [..])` as the **meet** of its alternatives: the
weakest guarantee they all share. A choice between `replicated` and `hashed` loses the common placement guarantee. It may
still produce several copies of each row. Treating it as ordinary partitioned input can multiply
the result of a subsequent gather or aggregate. The rule for consuming such a choice is unresolved.
[open question 27](open-questions.md#27-requirements-as-data-and-equivalence-properties).

**Size-1 sets.** On a set of size 1, `arbitrary(W)` and `single(W)` coincide, and checks treat any
non-replicated distribution on it as `single(W)`. So single-phase aggregates and `mode=single`
joins on `local[1]` need no exchange.

**Partitioning signature.** `sig` is the tuple (HashScheme including NullRouting, key types,
partition count or decision, assignment if any, W). The key types are the keys' `DataType`s
unchanged, so an exchange on an int32 key and one on an int64 key never have equal signatures. Two
edges are **co-partitioned** when their signatures are equal and their keys match positionally.
One exception: the build exchange of a `mark` join may differ from the probe exchange in
`NullRouting` alone (V10), because non-null keys route the same way under both
([Mark joins need the whole build](../part-2/03-exchanges.md#mark-joins-need-the-whole-build)).
A null-safe key pair changes nothing in the signature: under `NullRouting::hashed` a null key
hashes as the fixed null marker, so equal keys meet on one worker, null or not.

**Signatures at a source port.** A hash [source port](#exchangesource) has a signature too. Its
contract gives the scheme, the key types and the partition count, its received partitions give
the map, and W is the source's own set. So a source port and an in-plan hash exchange, or two
source ports, can be co-partitioned, and the join over them needs no further exchange. The far
side's set is never part of it.

**Hash rule.** Keys are first canonicalized (signed integers become int64, for example).
[Hash canonicalization in v1](extension-points.md#hash-canonicalization-in-v1) lists the form of
every key type; any other type is `unsupported` (V21). Canonicalization is part of `HashScheme`. A
row goes to partition `h_v1(canon(keys)) mod P`. Partition `p` goes to worker `p mod |W|`, to the
worker an assignment names, or, at a source port, to worker `i mod |W|` when `p` is the i-th
partition the port receives.

## Leaves and terminals

### Scan

Reads a table source on every worker of a set.

- **Parameters:** source (`TableSource`: a list of files, each a URI with an optional declared
  size; a [split manifest](#split-manifests); or a registered scan kind), columns, shards, an
  optional pushed predicate, optional fused filter applies.
- **Semantics:** each worker reads exactly its shard. Shards cover every split exactly once, or all
  splits on every worker when `replicated`. `Relation::scan` resolves the shard kind when the scan
  is built: the plan stores the list of splits each worker reads (or the rule and a manifest
  digest), and the fingerprint covers them and every declared file size. Nothing reassigns a split
  at run time, except under `shards=dynamic`, which the plan states. A pushed predicate is a
  pruning hint; it is exact only when the `Filter` above it is kept.
- **Files:** a URI is literal: no glob is expanded and no directory is listed. `prepare` resolves a
  relative path against the working directory of the preparing process; the plan and the
  fingerprint hold it as written. Building a scan opens no file.
- **Source check:** when a worker opens a Parquet file, and before it reads a row, the engine
  checks that every scanned column is in the file under its declared name and type, that every
  field the schema declares required is REQUIRED in the file's footer, and that a sized file has
  its declared size. Types are compared as logical types, whatever the file's encoding; no type is
  converted, and unread columns are not checked. A mismatch fails the execution with
  `source_mismatch`, located at the scan. `SourceCheck::at_prepare` also runs the check at
  `prepare`, on every file the plan binds
  ([Checking sources early](../part-1/06-prepare-and-execute.md#checking-sources-early)). What a
  registered scan kind checks is
  [open question 14](open-questions.md#14-host-registered-scan-kinds).
- **Dynamic shards:** under `Shards::dynamic()` the output is always `arbitrary(W)`. The workers
  of W claim the splits among themselves; claims never cross plans. `report.split_claims()`
  records them, and the resolved plan prints the scan as
  `shards=explicit_splits (resolved from dynamic)`
  ([Dynamic splits](../part-5/08-running-at-scale.md#dynamic-splits)).
- **Distribution:** `arbitrary(W)`, or `replicated(W)` with `Shards::replicated()`; `single(W)` on
  a size-1 set.
- **Side effects:** `none` for Parquet; a registered scan kind declares its own class.
- **Prints as:** `Scan lineitem [l_orderkey, l_shipdate]  on set1[4]  shards=files_round_robin`;
  the `pushed=`, `fused=` and `kind=` continuation lines, the manifest form and the per-worker
  split lists of `with_shards(true)` are in [Plan notation](plan-notation.md#node-lines-by-kind).

The shard kinds, for a set of n workers:

| Kind | Rule |
|---|---|
| `files_round_robin` | File i to worker i mod n. A builder rule over the source's file list. |
| `byte_ranges(target_bytes)` | Files laid end to end in list order and cut at every multiple of `target_bytes`; range j goes to worker j mod n, as one split per file it overlaps, and a row group belongs to the split holding its start. A builder rule over the source's file list and declared sizes: every file must be a [sized file](../part-2/02-workers-and-scans.md#sized-files), or `Relation::scan` fails with `invalid_plan`. |
| `replicated` | All splits on every worker. |
| `explicit_splits(per_worker)` | Each worker reads the list given for it. The list has one entry per worker. |
| `splits(list)` | The plan reads exactly these splits, dealt over the set: split i to worker i mod n. Which part of the table each plan reads is the host's choice, and covering the table across plans is the host's job. |
| `dynamic` | The workers of the set claim the splits at run time, each exactly once. |

#### Split manifests

A `SplitManifest` (`SplitManifest::create`) is an immutable, content-addressed list of splits that
a `TableSource` built with `TableSource::from_manifest` carries instead of a file list. A scan over
it stores its shard rule and the manifest's digest, which the fingerprint covers. Over a manifest,
`files_round_robin` deals entry i to worker i mod n, and `byte_ranges` is `invalid_plan`
([Split manifests](../part-5/08-running-at-scale.md#split-manifests)).

### Input

A named stream of batches the application supplies. An input is completed: every batch is supplied
before the execution starts. Live channels, which the application writes while the plan runs, come
later ([Feeding live inputs](../part-1/06-prepare-and-execute.md#feeding-live-inputs)).

- **Parameters:** name, schema, set W.
- **Semantics:** one bound `InputSource` per worker, in worker index order
  ([Named inputs](../part-2/04-ports-and-bindings.md#named-inputs)). The input ends after its last
  batch.
- **Distribution:** `arbitrary(W)`, or `single(W)` on a size-1 set.
- **Prints as:** `Input "recent_orders" on set0[1]`

### Values

Inline constant rows.

- **Parameters:** schema, batches, set W.
- **Distribution:** `single(W)`, or `replicated(W)`.

### ExchangeSource

A **source port**: the receiving end of an edge whose senders are in other executions, usually in
other processes. The host decides which sink ports it connects to
([Ports](../part-2/04-ports-and-bindings.md#ports)).

- **Parameters:** edge id (an `ExchangeId` the host chose), schema, a source
  [`PortContract`](#port-contracts), set W (default `WorkerSet::local()`).
- **Semantics:** a leaf that receives rows with the given schema on the workers of W. A hash source
  deals the partitions it receives to W in order: the i-th listed partition goes to worker
  `i mod |W|`. A worker's stream ends after an end of stream from every sender position the
  contract counts. A failed sender fails the source port, so a receiver never finishes with a
  sender's rows missing.
- **Distribution:** by the contract's mode. `hash`: `hashed(keys, sig)`, with the signature of
  [Signatures at a source port](#distributions). `broadcast`: `replicated(W)`; every worker of W
  receives every row. `gather`: `single(W)`, and W has one worker (V24). `round_robin`:
  `arbitrary(W)`.
- **Side effects:** `none`.
- **Prints as:** `ExchangeSource x2 hash(o_orderkey) partitions=0..3/4 <- 4 senders  on set1[4]`;
  one received partition prints `partition=2/4`
  ([Open plans](plan-notation.md#open-plans)).

### Output

A named result stream.

- **Parameters:** name.
- **Semantics:** one `OutputReader` per worker of its set, all in this process: one reader on a
  one-worker set, four on a four-worker set. To route results, put an `Exchange` before the
  `Output`
  ([Routing moves into the plan](../part-2/01-everything-in-the-plan.md#routing-moves-into-the-plan));
  preparation only binds a reader to each worker the `Output` names. Rows for another process
  leave through a sink port. Dropping a reader before its end closes that output; if every output
  is closed, the execution ends `closed`. Once its first batch reaches the host, an `Output` is
  `effectful`: a host that reruns the plan must account for the rows it already read.
- **Distribution:** requires its input on its own set.
- **Prints as:** `Output "result" on set0[1]`

### ExchangeSink

A **sink port**: the sending end of an edge whose receivers are in other executions. It is matched
to the source ports of its edge by the execution id and the edge id.

- **Parameters:** edge id (an `ExchangeId` the host chose), a sink
  [`PortContract`](#port-contracts).
- **Semantics:** a terminal. Every worker of its input's set is a sender: worker i is sender
  position `first_sender + i` of the contract. Each sender routes its rows by the contract's mode
  and sends end of stream to every receiving port, even after zero rows. A `gather` sink with
  `GatherOrder::merge(keys)` needs sorted input (V14). With `Durability::spooled`, each sender
  keeps its rows until its execution ends.
- **Distribution:** requires none beyond V14 and V24.
- **Side effects:** `none`.
- **Prints as:** `ExchangeSink x2 hash(o_orderkey) partitions=4 -> port`; a sink that shares its
  edge with other sending plans adds `senders=4..7/8`
  ([Open plans](plan-notation.md#open-plans)).

### ValueSink and ValueSource

**Value ports** carry runtime filter shares between plans
([Value ports](../part-2/04-ports-and-bindings.md#value-ports)). A filter is the only value that
crosses plans.

- **Parameters:** value id (a `ValueId` the host chose) and a `ValuePortContract`: the filter kind
  with its geometry, the key types, the senders and, on a sink, the first sender's position. The
  merge rule follows from the kind.
- **ValueSink:** a value terminal, built with `RuntimeFilter::value_sink`. Every worker of the
  filter's set sends its share. A Bloom filter that crosses plans needs `BloomGeometry::fixed`,
  because every sender must build the same geometry before it sees a key (V13).
- **ValueSource:** a value leaf, built with `RuntimeFilter::value_source`. It merges one share from
  every sender position under the merge rule of the kind (see [ValueExchange](#valueexchange)) and
  publishes one filter of scope `global` to every worker that applies it.
- **Optional:** a value port carries an optional value. If a share is late, its sender failed, or
  its sender never made contact, the source publishes no filter and its applies let every row
  through. `report.values()` records the filter as `skipped`. Value ports have no first-contact
  deadline, and a failed value sender does not fail its receivers. A contract mismatch on a value
  edge is still `binding_mismatch`.
- **Prints as** lines of the `values:` block: `ValueSink f1 spec=bloom(fixed 8MiB) keys=[int64] -> port`
  and `f1 = ValueSource spec=bloom(fixed 8MiB) keys=[int64] merge <- 4 senders`.

## Relational nodes

### Filter

- **Input:** S. **Parameters:** a boolean predicate in the input's scope.
- **Semantics:** keeps the rows whose predicate is true and drops those where it is false or null
  ([Nulls and NaN](../part-1/04-schemas-and-expressions.md#nulls-and-nan)). The output schema is
  the input schema.
- **Distribution:** preserves ordering and placement. A volatile predicate on replicas can accept different rows on different workers. Downstream multiplicity is unresolved ([open question 27](open-questions.md#27-requirements-as-data-and-equivalence-properties)).

### Project

- **Input:** S. **Parameters:** named expressions; output names are unique. Creates a new scope.
- **Distribution:** `hashed` and `ranged` survive only if every key passes through as a plain
  column; otherwise the result is `arbitrary`. `replicated` survives unless an expression is
  `volatile` ([determinism classes](extension-points.md#determinism-classes)). `sorted(keys)`
  survives if every sort key passes through as a plain column. State types survive only on plain
  columns.

### Aggregate

Grouped or ungrouped aggregation in one of four phases.

| Phase | Builder | Turns | Input contract |
|---|---|---|---|
| single | `aggregate(keys, measures)`, `aggregate_sets(sets, measures)` | values into values | S |
| partial | `aggregate_partial(keys, measures)`, `aggregate_partial_sets(sets, measures)` | values into state columns | S |
| combine | `aggregate_combine()` | states into states | B per group |
| final | `aggregate_final()` | states into values | B per group |

- **Output schema:** keys first, then the grouping id if the aggregate has grouping sets, then one
  column per measure. In partial and combine phases each measure column has a
  [state type](#aggregate-state-types). A combine or final takes exactly the keys plus the state
  columns of one partial signature (V5), and reads every column without a state type as a key.
  Which measure columns are nullable is under [Aggregate state types](#aggregate-state-types).
- **Grouping sets:** a single or partial aggregate may carry a `GroupingSets` value: its keys and
  an explicit list of sets, each a subset of the keys. Every input row is aggregated once per set.
  A row of set i has null in every key outside that set and i in the **grouping id**, where i is
  the 0-based position of the set in the list. The grouping id is an `int32` column that is never
  null, named `grouping_id` unless `GroupingSets::with_id_name` renames it. The list is in the
  plan and the fingerprint covers it, so every worker numbers the sets alike, and two equal sets
  in the list stay apart. A key that some set leaves out is nullable in the output.
  `GroupingSets::rollup` and `GroupingSets::cube` only build the list. SQL's `GROUPING(...)` is
  fixed per set, so a front-end computes it from the grouping id in a `Project` above the
  aggregate.
- **The grouping id is a key.** To a combine or final it is one more column without a state type,
  so it is hashed, grouped and printed like any other key, and the later phases take no
  grouping-set parameter.
- **Partial rows:** a partial or combine emits one or more state rows per group per worker. How
  many is the engine's choice; the final merges them.
- **Ungrouped:** an ungrouped partial emits at least one row per worker (its identity-state row
  when the worker saw no input), and an ungrouped final emits exactly one row, so an empty input
  still produces one result row. A grouping set with no keys, `()`, follows the same rule: the
  result has exactly one row for it.
- **Distribution:** grouped single and final need `single`, or `hashed` on a subset of the keys
  (V6). For a single-phase aggregate with grouping sets, only keys that are in every set count, so
  with a `()` set it needs `single`; for a final, the grouping id counts as a key. Ungrouped
  single and final need `single`. A hash or range property survives only when the output retains
  the distribution keys with the same values. For a partial with grouping sets, those keys must occur in every set.
  A partial grouping by `a` on input hashed by `b` drops `b` and yields `arbitrary(W)`.
  Partial and single reject multi-worker replicated input (V7).
- **Prints as:** `Aggregate partial keys=[l_returnflag] measures=[sum_qty = sum(l_quantity)]`;
  the single phase prints as plain `Aggregate`, and an ungrouped aggregate omits `keys=`. Grouping
  sets print after the keys, `sets=[(l_returnflag, l_linestatus), (l_returnflag), ()]`.

### Join

- **Inputs:** probe S, build B, and for a co-partitioned `mark` join with a plain key pair
  `<~ Statistics`, the build row count (V10). **Parameters:** join type, key pairs (left, right),
  each plain or null-safe, an optional residual built from a `JoinScope`, build side `left`,
  `right` or `auto` (default `right`), and an optional build row count
  (`JoinOptions::with_build_rows`).
- **Key types:** both keys of a pair have the same `DataType` (V4), for decimals the same
  precision and scale; one key may be nullable and the other required. An int32 key with an int64
  key, or `decimal(15,2)` with `decimal(12,2)`, is `invalid_plan`. No cast is inserted: to join on
  keys of different types, cast one side in a `Project` below the join and below its hash exchange.
- **Null-safe pairs:** a plain pair compares with `==`, so a null key matches nothing. A null-safe
  pair (`JoinKey::null_safe`, printed `<=>`) treats two nulls as equal and a null and a value as
  different, so its comparison is never unknown. One join may mix both kinds. A runtime filter
  with a key from a null-safe pair lets null keys pass (V18).
- **Semantics:** a hash join on the key pairs plus the residual; without keys it is a nested-loop
  join. A join never chooses its distribution: its inputs' distributions determine its mode.
- **Build side:** `auto` is allowed only when the mode is `co_partitioned` or `single`, where the
  build side is local to each worker and changes nothing another worker receives. Under
  `broadcast_build` and `decided` the build side follows from the exchanges, so `Plan::create`
  rejects `auto` with `invalid_plan`, a [check without a number](#checked-by-plancreate).
  `prepare` resolves `auto` deterministically from the plan, the engine build and the bound
  devices, with no cost search. The fingerprint covers `auto` as built. An explicit side the engine cannot honor fails `prepare` with `unsupported`. A
  `mark` join builds on its right input, because its left rows are the probe rows that get the
  mark: `BuildSide::left` and `BuildSide::auto_` fail at the builder call with `invalid_plan`.
- **Join types:** `inner`, `left`, `right`, `full`, `left_semi`, `left_anti`, `right_semi`,
  `right_anti`, `mark`.
- **Output schema:** left fields, then right fields; names must be unique, so rename first if
  needed. `left_semi` and `left_anti` output only left fields, the `right_*` kinds only right
  fields, and `mark` appends a nullable boolean `mark` column. Fields of a side that an outer join
  pads with nulls (the right side of `left`, the left side of `right`, both sides of `full`) are
  nullable in the output.
- **Mark:** the `mark` column follows SQL's `IN`: true when some build row matches, null when
  none matches but some comparison is unknown, and false otherwise. For one plain key pair without a residual, a
  non-matching probe row is null when the whole build holds a null key. A probe row with a null
  key is null when the whole build has any rows, and false when the build is empty. Under
  `co_partitioned` a worker sees only its share of the build, so the join has extra requirements
  (V10; see
  [Mark joins need the whole build](../part-2/03-exchanges.md#mark-joins-need-the-whole-build)).
  The build row count is a required value: the join holds back only its null-key probe rows until
  it arrives, and it adds an edge to the wait-for graph (V1). A null-safe comparison is never
  unknown, so a mark join with only null-safe key pairs and no residual answers only true or false, and V10
  does not apply to it. A mark join that mixes plain and null-safe pairs uses a broadcast or
  single build. The proof for an additional residual predicate is open. [Join coverage](open-questions.md#17-join-coverage)

The derived mode is one of four (V8):

| Mode | Requirement | Output distribution |
|---|---|---|
| `co_partitioned` | Both sides `hashed`, equal signature, keys aligned. A `mark` join with a plain key pair has extra requirements (V10). | `hashed`, on keys that depend on the join type (below). |
| `broadcast_build` | Build `replicated(W)`, probe on W. Illegal if the build side is preserved (V9). | The probe's distribution. |
| `single` | Both sides `single(W)`. | `single(W)`. |
| `decided` | Both input exchanges decided by the *same* Decision; checked per label (V10). | The meet of the alternatives, each derived for the join type. |

Under `co_partitioned`, the join type decides which keys the output is hashed on:

| Join type | Output distribution |
|---|---|
| `inner` | `hashed` on the left keys, or equivalently on the right keys. |
| `left`, `left_semi`, `left_anti`, `mark` | `hashed` on the left keys only. |
| `right`, `right_semi`, `right_anti` | `hashed` on the right keys only. |
| `full` | `arbitrary(W)`. |

An unmatched row of a preserved side has nulls in the other side's key columns but stays on the
worker its own key hashed to, so the output is hashed only on keys that are never null-padded. A
`full` join pads both sides, so neither key list holds.

A join whose inputs are on different worker sets is `invalid_plan`; the error says "insert an
exchange".

- **Prints as:** `Join inner keys=[l_orderkey == o_orderkey] build=right  mode=co_partitioned(x1, x2)`;
  a null-safe pair prints `<=>`, as in `keys=[c_custkey <=> o_custkey]`. The residual, `auto` and
  build-row-count forms are in [Plan notation](plan-notation.md#node-lines-by-kind).

### Sort

- **Input:** B. Sorts within each worker.
- **Distribution:** preserves distribution and adds `sorted(keys)`. A global order holds only on
  `single`, or on `ranged` followed by `gather order=by_worker`.
- **Order:** each key's `nulls_first` or `nulls_last` places the nulls; nulls last is the default,
  whatever the direction. Floating-point keys follow the total order of
  [Nulls and NaN](../part-1/04-schemas-and-expressions.md#nulls-and-nan): NaN comes after every
  other number under `asc` and before it under `desc`. `TopN` orders its keys the same way.

### TopN

- **Input:** B. Keeps the top n rows within each worker. `TopN` composes with itself, so one node
  serves as the local and the final step.
- **Per key:** built with `top_n_per_key(keys, n, order)`, it keeps the top n rows of each distinct
  key value within each worker. Null keys equal each other, as in grouping. The output schema is
  the input's. An empty order keeps any n rows of each key. This form also composes with itself:
  a local step, a hash exchange on the keys, and a final step.
- **Ties:** which rows are kept among rows that tie on the whole order, within one key in the
  per-key form, is the engine's choice.
- **Distribution:** preserves placement. With multi-worker replicated input, tied rows kept on
  each worker can differ, but simply gathering them still counts several copies ([open question 27](open-questions.md#27-requirements-as-data-and-equivalence-properties)). A global top-n holds only on `single`; a
  global top-n per key holds only on `single`, or on `hashed` on a subset of the keys (V14).
- **Prints as:** `TopN 10 [revenue desc, o_orderdate asc]`; per key,
  `TopN 1 [o_orderdate desc, o_orderkey asc]  per=[o_custkey]`, or `TopN 1  per=[o_custkey]` with
  an empty order.

### Limit

- **Input:** S, or B when its input is sorted. Passes the first n rows per worker. An `offset` is
  legal only on `single`.
- **Unsorted input:** which n rows pass is the engine's choice. The node works batch by batch and,
  when satisfied, **closes** its input ([Protocol facts](#protocol-facts)).
- **Sorted input:** the first n rows in that order pass; among rows that tie on the sort keys at
  the cut, which are kept is the engine's choice, as for `TopN`. The node is blocking and closes
  nothing, because the engine may deliver the batches of a sorted relation in any order.
- **Distribution:** as `TopN`. The output keeps the input's `sorted(keys)`.

### Window

Adds one column per function to every input row; no row is added or dropped. Rows with equal
window keys form a **window group** (SQL's `PARTITION BY`); without keys, all rows are one group.
A node has one of three forms:

| Form | Builder | Functions | Order keys | The value a row gets |
|---|---|---|---|---|
| whole | `window_whole(keys, measures)` | `count_star`, `count`, `sum`, `avg`, `min`, `max` | none | The measure over every row of its group. |
| ranking | `window_ranking(keys, order, rankings)` | `rank`, `dense_rank`, `row_number` | one or more | Its position in the group's order. |
| running | `window_running(keys, order, measures)` | `count_star`, `count`, `sum`, `min`, `max` | one or more | The measure over the rows of its group from the first, in the group's order, through the row itself. |

- **Input:** B. **Parameters:** window keys and order keys, which name plain columns of the
  input, and one or more functions of the node's form. Measure arguments are expressions in the
  input's scope. The IR has no other pairing of function and form: `avg` in the running form,
  `count_distinct` or `stddev_samp` in either measure form, a form without a function, and a
  ranking or running form without an order key each fail at the builder call with `invalid_plan`.
- **Output schema:** the input fields, then one column per function, in the order given; names
  are unique. Creates a new scope. A measure has the result type it has in a single-phase
  [`Aggregate`](#aggregate), and `sum`, `avg`, `min` and `max` are nullable. A ranking is a
  required `int64`.
- **Groups:** two rows are in one group when their window keys are equal as hash keys are equal
  ([Hash canonicalization in v1](extension-points.md#hash-canonicalization-in-v1)). A null key
  equals a null key.
- **Order:** the rows of a group are ordered key by key, each key with its direction and its null
  placement (nulls last unless the key says `nulls_first()`), in the sort order that
  [Hash canonicalization in v1](extension-points.md#hash-canonicalization-in-v1) defines. Rows of
  one group with equal order keys, nulls included, are **peers**.
- **Functions:** `rank` is 1 plus the number of rows of the group that sort before the row, so
  peers share a rank and a gap follows them. `dense_rank` is 1 plus the number of distinct order
  key values that sort before it. `row_number` is the row's position, from 1. A running measure
  is not shared among peers: each row's range ends at the row itself. As in an aggregate,
  `sum`, `avg`, `min` and `max` skip null arguments and are null while their rows hold none, and
  a sum outside its result type fails the execution with `execution`.
- **Ties:** which peer comes first is the engine's choice. It changes `row_number` and every
  running measure among peers, and nothing else. For a repeatable answer, add order keys until
  the order is total.
- **Distribution:** with keys, requires `single`, or `hashed` on a subset of the window keys;
  without keys, requires `single` (V27). Preserves the distribution.
- **Ordering:** requires none and keeps none; the output is unsorted.
- **Key preservation:** input columns pass through unchanged, but a filter applied below the node
  would change the results of the rows it keeps, so a `Window` ends a V18 lineage.
- **Determinism:** the most volatile class among its measure arguments. A node with `row_number`,
  and every running node, is `volatile`, because the plan cannot tell whether its order is total.
  **Side effects:** `none`.
- **Several functions:** the functions of one node share its form, keys and order. Functions that
  differ in any of the three go into stacked `Window` nodes; an upper node sees the columns of the
  lower one. Stacked nodes whose requirement the same exchange meets need no exchange between them.
- **Engine support:** a key, order key or argument type that an engine build does not run in a
  `Window` fails `prepare` with `unsupported` (V21).
- **Prints as:** `Window ranking keys=[o_custkey] order=[o_totalprice desc] rankings=[price_rank = rank()]`;
  the other forms are in [Plan notation](plan-notation.md#node-lines-by-kind).

### Union

- **Inputs:** k x S. A bag union. Input types are identical, names come from input 0, a field is
  nullable if it is nullable in any input, and all inputs are on the same set.
- **Distribution:** the common `hashed` if all signatures match and all arms hash on the same output positions in the same order; `replicated` if all inputs are
  replicated; otherwise `arbitrary`. Mixing replicated and non-replicated inputs is rejected (V11).
- **Set operations:** `Union` is the only set operation with a node of its own. The others are
  compositions: distinct `UNION`, `INTERSECT` and `EXCEPT` of `Union`, `Join` and `Aggregate`,
  and `INTERSECT ALL` and `EXCEPT ALL` of `Union`, `Aggregate` and [`Repeat`](#repeat)
  ([Set operations](../part-1/07-aggregates-joins-and-ordering.md#set-operations)).

### Repeat

Emits each input row as many times as an integer column of that row says, and drops that column.

- **Input:** S. **Parameters:** the count column, a plain column of the input with an integer
  type, signed or unsigned. A count column of another type, or an input with no other column,
  fails at the builder call with `invalid_plan`.
- **Semantics:** a row with count n appears n times in the output, so a count of 0 drops the row.
  A null or negative count fails the execution with `execution`.
- **Output schema:** the input fields without the count column, in input order. Creates a new
  scope.
- **Distribution:** requires none. Preserves the distribution, `replicated` included, unless the
  count column is one of its hash or range keys; then the output is `arbitrary(W)`.
- **Ordering:** requires none and keeps none; the output is unsorted.
- **Key preservation:** the kept columns pass through unchanged, but V18 does not name the node,
  so a `Repeat` ends a V18 lineage.
- **Determinism:** `deterministic`. **Side effects:** `none`.
- **Use:** `INTERSECT ALL` and `EXCEPT ALL` count the rows per distinct row and repeat each by a
  number computed from the counts
  ([Set operations](../part-1/07-aggregates-joins-and-ordering.md#set-operations)).
- **Prints as:** `Repeat count=copies`

### Choose

- **Inputs:** k arms, one per label of a Decision, plus `<~ Decision` and its deliveries. Every arm
  has the same schema, and every arm's root is on the same set.
- **Semantics:** passes on the rows of the arm the Decision chose. The other arms never run: their
  nodes end `closed` without reading input, and their sink ports send end of stream with no rows,
  so the receiving plans complete. Every arm is still prepared and bound, so the plan is the same
  under every label. Nodes shared by several arms run once per worker, and their rows wait for the
  label in memory that can spill. Exchanges inside an arm are digest-checked (see
  [Protocol facts](#protocol-facts)).
- **Distribution and ordering:** the meet of the arms, as for a decided distribution.
- **Validation:** V26. Each arm is also checked as a plan of its own.
- **Resolved form:** the `Choose` is replaced by the chosen arm.
- **Prints as:** `Choose <~ d1, d2`, with each arm headed by its label, `├─ [on_one] Sort ...`
  ([Choosing between subtrees](../part-2/06-adaptive-plans.md#choosing-between-subtrees)).

## Distribution nodes

### Exchange

Moves rows from the input's set S to a target set T. The senders are every worker of S. Keys are
checked when `relation.exchange(...)` runs and must be plain columns of the input.

| Mode | Builder | Semantics | Output distribution |
|---|---|---|---|
| gather | `Exchange::gather(to, order)` | \|T\| = 1. `any`; `by_worker` (sender 0 to completion, then 1, ...); or `merge(keys)`, which requires sorted input. | `single(T)`; sorted after `merge`. |
| hash | `Exchange::hash(keys, to, partitions, scheme)` | The [hash rule](#distributions). `NullRouting::to_all` sends null-key rows to every worker; only the build input of a `mark` join may read such an exchange (V28). | `hashed(keys, sig)` |
| broadcast | `Exchange::broadcast(to)` | Every row to every worker of T. | `replicated(T)` |
| range | `Exchange::range(keys, boundaries, to)` | Needs a global `Boundaries` with \|T\|-1 splitters c(1)..c(\|T\|-1); with c(0) minus infinity and c(\|T\|) plus infinity, partition i holds keys k with c(i) <= k < c(i+1), so a key equal to a splitter goes to the higher partition. Keys compare key by key in sort order, direction and null placement applied first, so `desc` puts the largest values on worker 0. Equal splitters leave an empty partition between them, and each key still lands in exactly one. | `ranged(keys, b)` |
| round_robin | `Exchange::round_robin(to)` | Spreads rows evenly. Which rows go where is the engine's choice. | `arbitrary(T)` |
| forward | `Exchange::forward()` | T = S; worker i sends to worker i, so nothing moves. | the input's distribution |
| decided_by | `Exchange::decided_by(d, alternatives)` | One labelled alternative per label of `d`, all with the same T. A non-moving alternative is `forward`, so the plan never changes. | `decided(d, [..])`, checked as the meet |

`Partitions` selects the partition count of a hash exchange: `one_per_worker()` (the default),
`fixed(count)` (partition p to worker p mod \|T\|), `decided_by(decision)`, or
`assigned_by(assignment)`, which takes its count from the histogram behind an
[`AssignPartitions`](#assignpartitions) value and sends each partition to the worker the
assignment names. The assignment is part of the partitioning signature.

Every exchange has a **durability**. Under `Durability::pipelined()`, the default, rows flow as
they are produced. Under `Durability::spooled()`, a sender keeps its output until the execution
ends, and a receiver reads a sender's output only after that sender finished. Set it with
`with_durability` on any exchange description; on a decided exchange it is set once, on the result
of `decided_by`, and applies to every alternative. Durability is part of the logical edge, so it is
in the fingerprint, and on a port it is a field of the port contract. Where the spool lives is the
engine's choice
([Failure, cancellation and recovery](../part-5/07-failure-cancellation-and-recovery.md#durability-pipelined-or-spooled)).

An exchange fixes what each receiver ends up with; how the rows get there is the engine's choice.
Decided and assigned exchanges, and hash exchanges with decided partitions, are digest-checked. See
Physical shape and Digests under [Protocol facts](#protocol-facts).

A `range` or `decided_by` exchange, and a hash exchange with decided or assigned partitions, stay
inside one plan: each depends on a runtime value that cannot cross plans, so no port mode
expresses it.

- **Prints as:** `Exchange x1 hash(l_orderkey) -> set1[4]`; a spooled exchange ends its line
  with `durability=spooled`, in every form. Decided, assigned and other forms are in
  [Plan notation](plan-notation.md#node-lines-by-kind).

### Port contracts

Each [`ExchangeSink`](#exchangesink) and [`ExchangeSource`](#exchangesource) carries a
**port contract**: the facts both ends of its edge must share. It is built once as a `PortContract`
value, `PortContract::builder(mode)` ending in `sink()` or `source()`, and building it checks it,
so a contract you hold is always complete
([Port contracts](../part-2/04-ports-and-bindings.md#port-contracts)).

| Field | Meaning |
|---|---|
| Schema | The sink's input schema, or the source's `schema` argument: names, types, nullability, and for partial aggregate state the [state types](#aggregate-state-types). |
| Mode | `hash`, `broadcast`, `gather` with its order, or `round_robin`, from `PortMode`. |
| Keys and hash scheme | For `hash`: the key columns, their types after canonicalization, and the scheme with its `NullRouting`. |
| Partition count | For `hash`: how many partitions the edge has. |
| Partitions received | For a hash source: the partitions this port receives, in the order it deals them to its workers. A sink sends every partition. |
| Senders | The number of sender positions on the edge, and on a sink the position of its first worker. |
| Durability | `pipelined` or `spooled`. |
| Versions | The IR version, the wire version, and the identities of everything on the edge: the types of the schema (extension and state types included) and the hash scheme ([Versioning](extension-points.md#versioning)). |

A value port's contract, a `ValuePortContract`, has the filter kind with its geometry, the key
types, the senders, and the merge rule of the kind.

At first contact on an edge, after `start`, both ends compare their contracts field by field
before any row crosses. They also check the edge as a whole: each partition of a hash edge has
exactly one receiving port, and each sender position belongs to exactly one sink port. Any
difference fails the plans at both ends with `binding_mismatch`, located at the port (V25). A
mismatch never hangs and never delivers rows.

The contract describes the edge: how many sender positions it has and which of them this plan's
workers take. Which plans hold the other positions, and on which sets they run, is the host's
business.

## Aggregate state types

A state column's `DataType` is a **state type**, `StateType{function, argument type, storage}`,
available through `DataType::state()`. It prints like `sum_state<decimal(38,2)>` and has a fixed
physical layout. A final aggregate needs only its input schema, because the measures travel in it.
The plan fixes the carrier of each state; it is never chosen per batch.

| Measure | State type | Storage | Combine | Final |
|---|---|---|---|---|
| `count_star`, `count(x)` | `count_state` | int64 | sum | value |
| `sum` of any integer type | `sum_state<decimal(38,0)>` | decimal(38,0) | sum | value |
| `sum(decimal(p,s))` | `sum_state<decimal(38,s)>` | decimal(38,s) | sum | value |
| `sum(float32)`, `sum(float64)` | `sum_state<float64>` | float64 | sum | value |
| `min`/`max(T)` | `min_state<T>`/`max_state<T>` | T | min/max | value |
| `avg(T)` | `avg_state<T>` | struct{sum: sum storage(T), count: int64} | fieldwise sum | sum / count, typed |
| `stddev_samp(T)` | `var_state` | struct{n int64, mean float64, m2 float64} | parallel-variance merge | sqrt(m2/(n-1)), null if n<2 |
| `count_distinct(T)` | `distinct_state<T>` | list\<T\> as a set | set union | cardinality |

- Floating-point sum, mean and variance can round differently when workers combine states in
  a different order. The reproducibility guarantee is [open](open-questions.md#16-expression-semantics).
- A sum's result type is its storage type. A sum over any integer type, signed or unsigned, returns
  `decimal(38,0)`. Its maximum is 10³⁸ − 1. DuckDB's signed 128-bit `HUGEINT` extends to
  2¹²⁷ − 1, so some values in DuckDB's result type exceed this decimal range. A sum outside the proposed result
  type fails the execution with `execution`.
- `min` and `max` compare with the order of
  [Nulls and NaN](../part-1/04-schemas-and-expressions.md#nulls-and-nan). Over a floating-point
  type, the `max` of a group that holds a NaN is NaN, and its `min` is NaN only when every
  non-null value is.
- The engine flattens struct states into their components when they cross an exchange or a port.
- `distinct_state` cannot cross an exchange or a port (V21). Plan a distinct count as a two-level
  grouping instead, as in [Aggregation](../part-3/02-aggregation.md).
- **Across ports.** A partial aggregate in one plan can send its states through a sink port, and a
  combine or final in another plan finishes them. The state types are in the schema, so they are
  in the port contract, and both ends of the edge compare them at first contact. How a state type
  is defined and spelled for hosts outside Sirius is
  [open question 39](open-questions.md#39-state-types-in-port-contracts).
- A `sum_state`, `min_state`, `max_state` or `avg_state` column is nullable when the aggregate is
  ungrouped or the measure's argument is nullable. An aggregate with a grouping set that has no
  keys counts as ungrouped here. A null state means the measure has seen no value yet: it is the
  identity state, and combine skips it. `count_state`, `var_state` and `distinct_state` columns are
  never nullable, because their identity is a zero count or an empty set.
- The result of `sum`, `min`, `max` or `avg` is nullable under the same condition, and in a final
  it is nullable exactly when its state column is. A `stddev_samp` result is always nullable, and
  a count never is.
- A nullable state column prints with the `?` mark, as in `total_revenue sum_state<decimal(38,4)>?`.

## Runtime-value nodes

### Optional and required values

| Kind | Produced by | Optional or required | When it is missing |
|---|---|---|---|
| `Filter` | `RuntimeFilterBuild`, merged by `ValueExchange` | optional | Every row passes. A `wait=up_to(t)` apply first waits at most t. |
| `Statistics` | `Observe`, merged by `ValueExchange` | required | The consumer waits; if it fails or is skipped, the execution fails. |
| `Boundaries` | `ComputeBoundaries` | required | As Statistics. |
| `Decision` | `Decide` | required | As Statistics. |
| `Assignment` | `AssignPartitions` | required | As Statistics. |

Each producing worker ends exactly once, in one of four completion states: `published`, `skipped`,
`failed` or `cancelled`. A skipped or failed filter counts as missing; a skipped or failed required
value fails the execution with `execution`. While a consumer waits for a required value, its
pending input waits in memory that can spill.

### Value scope

Every value has a `ValueScope`:

- `partial`: built from this worker's rows only;
- `partition(xK)`: complete for the rows of the partitions of exchange xK that this worker holds;
- `global`: complete for all rows.

`merge_to(set)` inserts a [`ValueExchange`](#valueexchange) and produces a `global` value.

### RuntimeFilterBuild

- **In -> out:** data S -> the same data, plus `~> Filter`.
- **Parameters:** keys, `RuntimeFilterSpec` (`bloom(geometry)`, `in_list(max_values)`, `min_max()`,
  combined with `or_else`), and the spec's null rule, `NullKeys::discard` (the default) or
  `NullKeys::pass`. A filter never stores a null key.
- **Semantics:** publishes after it has seen its complete input on this worker. Data passes through
  unchanged, so distribution is preserved. Over an input closed before its end, it ends `skipped`:
  it never publishes a filter built from part of its input.
- **Scope:** `global` if the input is `replicated` or on a size-1 set; `partition(xK)` if the input
  is `hashed` by xK on exactly the filter keys; otherwise `partial`.
- **Prints as:** `RuntimeFilterBuild keys=[o_orderkey] spec=bloom(fixed 8MiB)  scope=partial ~> f1`;
  `NullKeys::pass` prints `nulls=pass` after the spec.

### RuntimeFilterApply

- **In -> out:** data S plus `<~ Filter` -> data.
- **Semantics:** drops only rows whose key is definitely absent, so there are no false negatives.
  A row with a null in a filter key is dropped under `NullKeys::discard`, because no plain key
  pair matches it, and passes under `NullKeys::pass`. `wait=never` takes a snapshot of the filter
  at each checkpoint. `wait=up_to(t)` holds the input for at most t; if the filter has not arrived
  by then, rows pass unfiltered, so a bounded wait never fails the execution.
  `push_filters_into_scans` fuses an apply into the `Scan` below it.
- **Legality:** V16-V18.
- **Prints as:** `RuntimeFilterApply [l_orderkey] <~ f2  wait=never`

### ValueExchange

- **In -> out:** values from every worker of S -> one value on every worker of T.
- **Semantics:** every receiver ends up with the merge of every sender's share, a `global` value.
- **Mode:** `merge`, with one rule per kind:
  - **Filter:** Bloom by OR (geometry, hash and key domain identical, V13); min-max by min and max;
    in-list by union, which on overflow degrades along `or_else` deterministically (if any share
    degrades, all do). The merged filter is `published` only if every partial is. The partials
    share one null rule (V13), and the merged filter keeps it.
  - **Statistics:** sums rows and bytes, pools samples. Each pooled sample keeps the row count
    of the worker that drew it. A pool is ordered by sender index before a policy or
    `ComputeBoundaries` reads it, so it does not depend on arrival order.
  - **Decision, Boundaries, Assignment:** delivered as-is, since they are already global.
- Every merge rule is associative and commutative, so the order and grouping of shares never
  change the result.
- With one sender it delivers the value to every receiver
  ([Deciding on a leader](../part-2/06-adaptive-plans.md#deciding-on-a-leader)).
- **Prints as** a `values:` line: `f2 = ValueExchange merge f1 -> set1[4]`

### Observe

- **In -> out:** data S -> the same data, plus `~> Statistics`.
- **Parameters:** `StatisticsSpec`: `rows()`, `bytes()`, `key_sample(keys, rows_per_worker)` or
  `partition_bytes(keys, P, scheme)`, a histogram of logical bytes per partition, hashed as an
  exchange with the same keys, scheme and partition count would hash. Histograms merge by
  element-wise sum. A `key_sample` share carries up to `rows_per_worker` keys and the number of
  rows the worker saw, so a later `ComputeBoundaries` can weight it.
- **Units:** `rows` counts rows. `bytes` counts **logical bytes**, computed from Arrow type widths:
  fixed-width columns as width times rows, plus the payload lengths of strings and lists. It never
  counts encoded, compressed or device bytes, so two engines, or a spilled and a resident batch,
  report the same number.
- **Semantics:** never blocks; publishes at its input's EOS. If its input closes early, it
  publishes what it saw, flagged `truncated`. A merged value is truncated if any share is. A
  truncated count of zero cannot prove that a mark join's build was empty. If that proof is
  still required, the producer must finish counting or the execution must fail.
- **Prints as:** `Observe bytes ~> s1`, or `Observe partition_bytes(o_custkey, 16) ~> s1`

### ComputeBoundaries

- **In -> out:** `<~ Statistics` (a global key sample) -> `~> Boundaries`.
- **Semantics:** pure and deterministic; produces \|T\|-1 splitters for a range exchange to T. It
  reads the pooled sample in sender order and weights each worker's sample by the number of rows
  that worker saw. The proposal does not specify what the required value carries if the whole
  sample is empty and there is more than one destination. The value is digest-checked ([Protocol facts](#protocol-facts)).
- **Prints as** a `values:` line: `b1 = ComputeBoundaries s2 -> set1[4]`

### Decide

- **In -> out:** `<~ Statistics` (global) -> `~> Decision`.
- **Semantics:** a pure policy. `threshold(metric, at_most)` yields `[label_at_most, label_above]`;
  `partition_count(target_bytes, min, max)` yields ceil(bytes / target) clamped to [min, max]. Its
  input must be global wherever the policy runs (V15). Each dependent worker receives the same
  label, whether it evaluates the policy itself or receives a delivered decision. Policy inputs are integers or decimals only (`Metric::rows`,
  `Metric::bytes` and integer targets), so floating-point rounding cannot make two workers
  disagree. Each decision is recorded in the `ExecutionReport`.
- **Prints as** a `values:` line:
  `d1 = Decide threshold(s2.bytes, at_most=64MiB) -> [broadcast, partitioned]`

### AssignPartitions

- **In -> out:** `<~ Statistics` (a global `partition_bytes` histogram) -> `~> Assignment`.
- **Semantics:** a pure policy that maps each of the histogram's P partitions to a worker of the set
  it controls. `balanced` takes partitions largest first, ties by partition index, and gives each to
  the least-loaded worker so far, ties by worker index. Its inputs are integers, and its input must
  be global wherever the policy runs (V15). Every consumer must receive the same map. The `Assignment`
  is a required value and is digest-checked ([Protocol facts](#protocol-facts)).
- **Used by:** `Partitions::assigned_by(assignment)` on a hash exchange; both sides of a
  co-partitioned join use the same assignment (V20).
- **Prints as** a `values:` line: `a1 = AssignPartitions balanced(s2) -> set1[4]`; the resolved
  map is under [Resolved form](plan-notation.md#resolved-form)
  ([Running at scale](../part-5/08-running-at-scale.md#skew-more-partitions-than-workers)).

## Protocol facts

The exchanges, ports and value edges of a plan imply a protocol between workers. It needs no
configuration.

- **EOS.** Every sender sends end of stream to every receiver of every exchange and every port
  edge, even after zero rows. End of stream carries its sequence number, so a receiver can tell a
  complete stream from one with a gap. A receiver is complete after EOS from every sender and
  delivery of each stream through its final sequence number. Duplicates are idempotent. A gather
  has one receiver, its target worker.
- **Close.** A satisfied `Limit` over unsorted input closes its input. Across an exchange, close
  goes upstream to every sender, and across a source port it reaches the sending plans the same
  way. A sender drops further batches for that receiver and still sends EOS. A worker whose every
  receiver has closed stops early and ends `closed`, which is not a failure. It still ends every
  value edge it produces: a filter ends `skipped`, an `Observe` publishes with a `truncated` flag,
  and a required value is published or the execution fails
  ([Close is not end of stream](../part-5/07-failure-cancellation-and-recovery.md#close-is-not-end-of-stream)).
- **Failure inside a plan.** Any failure on any worker fails the whole execution. Failure travels
  along the plan's edges in both directions, downstream to receivers and upstream to senders. The
  worker where the error happened ends `failed`; every worker stopped by the failure ends
  `cancelled`. The origin is preserved in the diagnostic. If failures race, choosing one origin
  for all readers and `wait()` would require an agreement rule
  ([open question 4](open-questions.md#4-coordination-and-failure)). A failure that affects only
  a filter degrades that filter to `skipped`.
- **Failure across ports.** A failed sender fails its receivers: each plan that receives on one of
  its sink ports fails, with an error located at its source port, so a receiver never finishes with
  a sender's rows missing. When an execution ends for any reason, all its ports close, and the
  senders to a closed source port stop sending to it. Value ports are the exception: a failed value
  sender leaves the filter unpublished, and the consumer runs unfiltered
  ([Edge lifetime](../part-2/04-ports-and-bindings.md#edge-lifetime)). Sirius never reruns a plan;
  the host reruns what it chooses, with a new execution id.
- **Cancellation.** Cancellation is idempotent. It stops this execution, travels along its edges
  like a failure, and closes its ports, with the same effect on connected plans as a failure.
- **Message keys.** Every message is keyed by (execution id, edge id, sender, partition,
  sequence). The execution id is the host's opaque `ExecutionId`, shared by every plan of one host
  query; inside a plan, exchanges use it with the ids `Plan::create` gave them. The sequence counts
  from 0 per stream. A receiver drops duplicates and detects gaps. The wire knows only these
  logical ids; how a port finds the other end of its edge is outside the bindings
  ([Connecting plans](../part-2/04-ports-and-bindings.md#connecting-plans)).
- **First contact.** At `start`, each port contacts the other ends of its edge, and both ends
  compare their [port contracts](#port-contracts) before any row crosses (V25). A mismatch is
  `binding_mismatch`. Agreement on one edge says nothing about another edge of the same plan. The
  proposed `PrepareOptions::with_first_contact_deadline` bounds the wait on a data port: a port
  whose other end has not answered in time fails with `transport`. Value ports have no deadline.
- **Scheduling.** The scheduler runs the tasks of many plans in one process like an async runtime.
  A task waiting on input yields and holds no GPU and no memory reservation. So a plan waiting on
  an empty source port never keeps its producer from running, and a host may start the consumer
  first. There is no explicit limit on the number of concurrent queries
  ([Scheduling and admission](../part-2/04-ports-and-bindings.md#scheduling-and-admission)).
- **Durability.** On a `spooled` exchange or port edge, a receiver reads a sender's rows only
  after that sender finished, and the sender keeps them until its execution ends
  ([Durability](../part-5/07-failure-cancellation-and-recovery.md#durability-pipelined-or-spooled)).
  Whether Sirius may rerun a consumer from spooled ports is
  [open question 41](open-questions.md#41-rerunning-from-spooled-ports).
- **Digests.** Every batch and end of stream on a decided exchange, on a hash exchange with
  decided partitions, or on any exchange inside an arm of a `Choose`, carries a digest of the label
  its sender used. Every delivered `Boundaries` or `Assignment` value carries a digest of its
  contents, and so does every batch on an assigned exchange. A receiver that sees a digest other
  than its own fails the execution with `execution`. Digests never cross ports, because no runtime
  decision does.
- **Credits.** Transports grant credits per logical stream (one edge, one sender, one receiver),
  inside a plan and on port edges. Only streaming queues are bounded by credits. A
  **barrier queue**, whose consumer may wait for something else first, accepts everything it is
  sent and spills: the router of an exchange that needs a required value, a join's build, a join's
  probe while its build is incomplete, and each per-sender queue of a gather that reads its senders
  in a fixed order, `merge` or `by_worker`
  ([Running at scale](../part-5/08-running-at-scale.md#credits-and-deadlock-freedom)).
- **Physical shape.** The engine chooses how each edge is carried out: a hand-off on the same
  device or a peer copy between GPUs, chunking, compression, flow control and credits, direct
  delivery or forwarding through an intermediate worker, a relay or multicast broadcast, where a
  spool lives, how dynamic split claims are served, and the reduction shape of a value merge (all
  to all, a tree or a ring). A port's transport between processes is the engine's choice too. None
  of these changes what a receiver ends up with. Where the plan says `arbitrary`, the engine also
  chooses batch boundaries, which rows a `round_robin` sends where, and which n rows a per-worker
  `Limit` keeps; in a `Window` it chooses which peer comes first. Results are deterministic up to
  the nondeterminism SQL already allows
  ([Where the plan says `arbitrary`](../part-2/01-everything-in-the-plan.md#where-the-plan-says-arbitrary)).

## Validator invariants

Each invariant has a number you can cite. The checks run at three gates: `Plan::create` checks the
plan on its own (V1-V20, V24 and V26-V28), `prepare` checks it against this engine build, the
bound GPUs and the bindings (V21-V23), and first contact checks each port edge (V25).
[The invariants](../part-2/07-validation.md#the-invariants) gives the full reason and an
example error for each.

### Checked by `Plan::create`

| # | Invariant | Why |
|---|---|---|
| V1 | The wait-for graph is acyclic: the data and value edges, the ordered waits (a required value before rows, a join's build before its probe, every sender before a merge step), and the credit waits into streaming queues. | Rules out cycles among the waits represented in the plan. Waits across ports belong to the scheduler, which never lets a waiting plan keep its producer from running. |
| V2 | Every node runs on one worker set: a leaf names its set, and every other node runs on its input's. The inputs of a join or a union are on one set. Only an exchange moves rows to another set. | Every node needs a place to run, and rows move between workers only through a node that says so. |
| V3 | Output names are unique. Inputs are unique by name. Exchange and value ids, port ids included, are unique. | Readers, input bindings and wire messages address them by name or id. |
| V4 | Expressions reference only their input scope. Operands of arithmetic and comparisons have the same type. Predicates are boolean. Both keys of a join pair have the same type, and `Union` inputs have identical types. No cast is inserted. | Nothing is converted implicitly, and keys of one type hash and compare alike on every worker. |
| V5 | A combine or final input is exactly the keys plus the state columns of one partial signature. Over a source port, its schema is the input. | The final phase reads its measures from the schema alone. |
| V6 | Grouped single or final input is `single`, or `hashed` on a subset of the group keys. For a single-phase aggregate with grouping sets the group keys are those in every set; for a final they include the grouping id. | Every group must be complete on one worker. |
| V7 | Partial and single never consume `replicated` on \|W\| > 1. | Each worker would count the same rows again. |
| V8 | A join is co_partitioned, broadcast_build, single or decided. Either input may come from a source port. | Matching rows must meet on the same worker. |
| V9 | No broadcast_build where the build side is preserved (right/full with build=right; left/full with build=left; right_semi/right_anti with build=right; left_semi/left_anti with build=left). | Every worker would emit the unmatched build rows, duplicating them. |
| V10 | `mark` with a co-partitioned build and a plain key pair requires exactly one key pair, (a) `NullRouting::to_all` on the build exchange, which may differ from the probe's `hashed` in that one field, and (b) a global `rows` Statistics of the build input through `with_build_rows`, merged from an `Observe rows()` that sits directly below the build exchange with no `Filter` or `Limit` between them. For this key-only test the join needs to know whether any build row exists. A truncated zero cannot establish this. Decided joins are checked per label, and both exchanges use the same Decision. A broadcast or single mark join needs neither, and neither does a mark join whose key pairs are all null-safe. The build is the right input, as for every `mark` join. Over a source port, which carries no statistics, a mark join with a plain key pair needs a broadcast or single build. | A probe row's mark depends on the whole build, and one worker holds only its share; each label must be a legal join. |
| V11 | `Union` and `Output` reject a mix of `replicated` and non-replicated inputs. | Replicated rows would be counted once per worker. |
| V27 | The input of a `Window` with keys is `single`, or `hashed` on a subset of the window keys. The input of a `Window` without keys is `single`. | Every row of a window group must be on one worker. |
| V28 | A hash exchange with `NullRouting::to_all` is read only by a `mark` join, as its build input. | Rows with a null key are on every worker, so any other reader would see them once per worker. |
| V12 | A value edge between different sets, or from a non-global scope to another worker, passes through a `ValueExchange`. Between plans it passes through a value port. | Everything that moves between workers is a node. |
| V13 | Merged filter partials share kinds, geometry (`fixed`, or `sized_by` the same global statistic), hash, key domain and null rule. A filter that crosses plans has `fixed` geometry. | Bloom OR and in-list union are only correct over identical layouts. |
| V14 | A TopN or Limit over multiple workers gives a per-worker bound. A single worker proves a global bound, and hashing on a subset of the group keys proves a per-key bound. An offset requires `single`. `gather merge` input, to an exchange or a sink port, is sorted on its keys. `range` uses a global Boundaries on the same keys. | Checks the guarantees the constructed plan supplies. Omitting a global step can produce a valid plan for a different query. |
| V15 | Inputs to `Decide`, `ComputeBoundaries` and `AssignPartitions` are global on the workers evaluating the policy. The resulting value reaches every worker it controls. | Computing the policy locally or delivering its result must produce one common value. |
| V16 | A `partial` filter is never applied. | It would drop rows that match on another worker. |
| V17 | A `partition(xK)` filter is applied only on the same set, to a relation `hashed` with xK's signature on the corresponding columns, on the same worker. | It is complete only for the rows that partition holds. |
| V18 | A filter built in the plan is applied only on the probe-side lineage of the join whose build feeds it, or it leaves through a value sink and its build sits on the lineage of a sink port. A filter from a value source is applied only on the probe-side lineage of a join whose build side reads a source port. A lineage passes only key-preserving nodes (Filter, Project passing the filter keys through unchanged, and Exchange of any mode, including decided exchanges), and the join type discards non-matching probe rows. A filter with a key from a null-safe pair of that join has `NullKeys::pass`. | Pruning must remove only rows the join would discard anyway, and a null-safe pair can match a null key. |
| V19 | `forward` has T = S. `gather` has \|T\| = 1. All alternatives of a decided exchange share T. | Forward moves nothing, a gather has one destination, and the plan must be the same under every label. |
| V20 | Partitions decided by a Decision, or assigned by an Assignment, are used identically on both sides of a co-partitioned join. | Both sides need the same partition count, and the same partition-to-worker map, to stay co-partitioned. |
| V26 | A `Choose` has one arm per label of its Decision, all with the same schema. Its handles are the Decision and one-sender deliveries of it, global together on every set that runs a node of any arm. The Decision's inputs come from outside every arm, and a value made inside an arm is consumed only inside it. | Every worker that might run an arm knows the label without asking, and an arm that is not chosen never publishes a value. |
| V24 | Every port's contract fits the plan around it. A sink port's hash keys are columns of its input, with the contract's key types, and its sender positions fit the edge: `first_sender` plus the size of its set is at most `senders`. A source port's schema matches its contract, and partial aggregate state carries its state types. A hash source receives at least one partition, each at most once and none beyond the partition count. A gather source sits on a one-worker set. A value source's key types match the keys of every apply that reads it, and a Bloom filter on a value port has `fixed` geometry. | A port's contract is everything the far side relies on, so it must be true of this plan. |

`Plan::create` also makes three checks without a number: it rejects a shared node whose subtree
contains an `Input`, a `volatile` node or an `effectful` node, unless its consumers all sit in
different arms of one `Choose` ([Shared subplans](extension-points.md#shared-subplans)); a decided
exchange whose alternative sets its own durability; and a [join](#join) whose build side is `auto`
while its mode is `broadcast_build` or `decided`. All three fail with `invalid_plan`. Before that,
each builder call resolves the function, state type, policy, hash scheme, scan kind or value kind it
names in its [registry](extension-points.md#closed-and-open-lists); an unknown name fails with
`invalid_plan` too.

V18 splits across plans. The sending plan checks that the filter's build sits on the lineage of a
sink port, and the receiving plan checks the apply against its join. That the filter was built
from the rows the join's source port receives is the host's promise: Sirius cannot see the other
plan. How a host states that promise is
[open question 9](open-questions.md#9-open-plan-composition).

### Checked by `prepare`

A plan that fails V21 or V22 fails with `unsupported`; it is never replanned and never falls back.
A plan whose bindings fail V23 fails with `binding_mismatch`.

| # | Invariant | Why |
|---|---|---|
| V21 | Every node, type, function and value kind is supported by this engine build and the bound GPUs, including types that cross exchanges and ports and key types the hash scheme defines. | The host can report an unsupported operator or type before running the plan. |
| V22 | Registered scan kinds are implemented. | A host-registered source needs its reader in this process. |
| V23 | Every worker of every set is bound exactly once to a GPU of this context. Every `Input` is bound, with one source per worker of its set and the `Input`'s schema. | Every logical worker needs exactly one place to run. |

`prepare` also resolves relative scan paths. It opens no file unless `SourceCheck::at_prepare` asks
for the early source check. That check is not a plan invariant: it compares files with the plan
and fails with `source_mismatch` ([Scan](#scan)).

### Checked at first contact

| # | Invariant | Why |
|---|---|---|
| V25 | Both ends of every connected port edge agree on its contract, field by field, and the edge is complete: each partition of a hash edge has exactly one receiving port, and each sender position belongs to exactly one sink port. A value port edge compares its filter kind, geometry, key types and senders the same way. Checked on each edge before any row crosses (see [Port contracts](#port-contracts)). | A difference would hang the receivers or route rows wrongly. |
