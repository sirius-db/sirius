# Validation

Most mistakes show up before a worker starts. A join can reject mismatched partition keys as you
build it. A valid plan may still need a function a particular engine lacks, or a GPU the host has
not bound. The proposed API reports these failures separately.

## Three gates

Checks run at three points, in this order:

| Gate | Invariants | Error code | Needs |
|---|---|---|---|
| `Plan::create` (and `Plan::from_root`) | V1-V20, V24, V26-V28 | `invalid_plan` | nothing: no GPU, no context |
| `Context::prepare` and `prepare_with` | V21-V23; the source check under `SourceCheck::at_prepare` | `unsupported`, `binding_mismatch`, `source_mismatch` | a context and bindings, so it knows this engine build and this context's GPUs |
| First contact on a port edge, after `start` | V25 | `binding_mismatch` | the other end of the edge |

A successful constructor returns a structurally valid plan. You can exercise these checks in a
unit test with no GPU.

Every plan is valid on its own, including a plan with ports. A port's contract states the facts
about the far side that the plan relies on, so `Plan::create` checks the plan against them: a join
over two source ports checks that they are co-partitioned, a final aggregate over a source port
checks that its schema holds the keys and state columns of one partial signature, and a mark or
nested-loop join can require a broadcast source on its build side. First contact then checks that
the far side keeps the contract. A runtime filter that crosses plans splits V18 between the plan
that builds it and the plan that applies it
([Filters across plans](05-runtime-filters.md#filters-across-plans)).

Builder methods check what is local to the node they create. Column scope, types and key names
(V4, V5) fail on the call that introduces them. A node that cannot derive its output, such as a
join whose inputs sit on two different sets, fails at once with a hint to insert an exchange.

Rules that span more than one node are checked at `Plan::create`: a filter's apply and the join
that feeds it (V18), a decision and every set it controls (V15), both sides of a co-partitioned
join (V20).

Rewrites pass the same gate. Every `rewrite::` function returns `Result<Plan>`, validated like any
other plan (rule 6), so a rewrite cannot produce a plan you could not have built.

## Reading an error

Every error has a code and a message. Errors from the plan gates add a `PlanLocation`: the `NodeId`
of the offending node. Errors from a running execution also carry the worker they happened on, by
set and index, as in `set1#2`. An error at a port names the port's edge id.

In C++ these are the fields `code`, `message`, `location` and `worker` of `Error`. In Rust the
variant is the code and holds the rest, for example `PlanError::Invalid` at the first gate
([API at a glance](../reference/api-at-a-glance.md#errors) lists every code with its variant).

Here the lineitem side is hashed into 16 partitions and the orders side into four. Both target
the same four workers. The join still rejects the inputs because the exchange signatures differ.

```cpp
auto joined = left.join(right, JoinType::inner, std::move(on), JoinOptions::defaults());
if (!joined) std::cerr << joined.error().message << '\n';
```
```rust
if let Err(error) = left.join(&right, JoinType::Inner, on, JoinOptions::default()) {
    eprintln!("{error}");
}
```

```text
invalid_plan: V8: Join inner keys=[l_orderkey == o_orderkey] has no legal mode:
  hash(l_orderkey) partitions=16 and hash(o_orderkey) partitions=4 have different signatures.
  Use the same Partitions on both exchanges.
```

When validation runs on an assembled plan, the diagnostic can also identify the join in
`explain()`. A builder error can occur before the join has a canonical id.

## The invariants

Each entry gives the rule, its reason and an example error. The examples use the running example's
tables and worker sets.

### Structure and names (`Plan::create`)

**V1. The wait-for graph is acyclic.**

- *Why:* a cycle means some node waits for its own output. Even when each builder call uses
  only existing handles, pairing a source and sink can introduce a cycle. `Plan::create`
  checks every plan, including the output of a rewrite.
- *Example:* `invalid_plan: V1: ExchangeSink x1 depends on its own ExchangeSource x1.`
- *Waits:* include required data and value dependencies, ordered waits and credit waits.
  Optional filters have bounded waits and add no required dependency. V1 checks the waits
  visible in this plan.
  Progress also depends on the runtime scheduling runnable work, making buffer space and
  propagating close or failure
  ([Credits and deadlock freedom](../part-5/08-running-at-scale.md#credits-and-deadlock-freedom)).
- *Across ports:* V1 includes the local path from a sink to a source of the same data edge.
  For example, a sink that needs rows from its own source before it can send anything would
  wait forever. Q7 sends and receives on the same edge, but the sending scan can run
  independently. The host checks for cycles that span plans, where no single plan sees all
  the dependencies.

**V2. Nodes between two exchanges share one set.**

- *Why:* rows move between workers only through an exchange. A node whose inputs sit on two sets,
  such as a join, would have a worker with only half its input. Sets are handles, so a set exists
  only where the plan uses it, and its size is fixed when it is made. Each `WorkerSet::create` call
  makes a distinct set, so two sets of four workers, `set1[4]` and `set2[4]`, are still two sets.
- *Example:* `invalid_plan: V2: Join inner keys=[l_orderkey == o_orderkey] reads set1[4] on the
  left and set2[4] on the right; insert an exchange so both inputs are on one set.`

**V3. Input and output names are unique within their kind. Each edge has a unique typed id.**

- *Why:* an id names the edge. A plan may hold one sink and one source on it, as Q7 does
  for `x1` and `f3`. Each direction occurs at most once per edge in the plan. An internal
  exchange cannot reuse a port id. A value sink names the value it sends separately, so a
  local build can feed a sink whose edge also has a source in this plan.
- *Example:* `invalid_plan: V3: two Output nodes are named "result".`

### Scope and types (`Plan::create`, usually caught by the builder)

**V4. Expressions reference only their input scope. Operands of arithmetic and comparisons have
the same type. Predicates are boolean. Both keys of a join pair have the same type, and union
inputs have identical types.**

- *Why:* a column from another relation has no value here. No type is converted implicitly, so
  the plan shows every cast, and equal keys of one type hash to the same partition on both sides.
- *Example:* `invalid_plan: V4: join key pair (l_linenumber int32, o_orderkey int64) has different
  types; cast one side in a Project first.`

**V5. A combine or final input is exactly the keys plus the state columns of one partial
signature.**

- *Why:* a final aggregate has no measure list. It reads the measures from the state types in its
  input, so any other column between the phases makes them ambiguous. The grouping id of an
  aggregate with grouping sets has no state type, so the later phases read it as a key.
- *Example:* `invalid_plan: V5: Aggregate final input column revenue decimal(38,4) is not a state
  column; project after the final aggregate instead.`

### Distribution (`Plan::create`)

**V6. The input of a grouped single-phase or final aggregate is `single`, or `hashed` on a subset
of the group keys. For a single-phase aggregate with grouping sets the group keys are those in
every set; for a final they include the grouping id.**

- *Why:* a one-phase grouped aggregate must see every row of a group on one worker. With grouping
  sets that must hold for every set at once, so only keys in every set help, and a `()` set needs
  all rows on one worker.
- *Example:* `invalid_plan: V6: Aggregate keys=[o_orderkey, o_orderdate] reads
  arbitrary(set1[4]); a group's rows may be on several workers. Use aggregate_partial and
  aggregate_final with an exchange, or hash on the keys first.`
- *Example* (with grouping sets): `invalid_plan: V6: Aggregate keys=[l_returnflag, l_linestatus]
  sets=[(l_returnflag, l_linestatus), (l_returnflag), ()] reads hashed(l_returnflag) on
  set1[4]; no key is in every set, so the rows of () may be on several workers. Use
  aggregate_partial_sets and aggregate_final with an exchange on the keys and grouping_id.`

**V7. A partial or single-phase aggregate never consumes `replicated` rows on a set larger than
one.**

- *Why:* every worker holds every row, so each worker would count it again.
- *Example:* `invalid_plan: V7: Aggregate partial reads replicated(set1[4]) from Scan nation
  shards=replicated; every row would be counted 4 times.`

**V8. A join has a legal input distribution for each possible decision.**

- *Why:* rows with equal keys must meet on one worker. These four modes guarantee it.
- *Example:* the co-partitioning error above.

**V9. A join that preserves its build side is never broadcast_build.**

- *Why:* each worker sees only its own probe rows, so it cannot know whether a build row matched
  on another worker. Unmatched build rows would be emitted once per worker, some of them wrongly.
- *Example:* `invalid_plan: V9: Join right keys=[c_nationkey == n_nationkey] build=right preserves
  build rows, so its build cannot be broadcast; hash both sides instead.`

**V10. A key-only `mark` with a co-partitioned build and an ordinary equality pair requires exactly
one key pair, (a) `NullRouting::to_all` on the build exchange and (b) a global `rows` Statistics of the build input
through `with_build_rows`. Decided joins are checked per label, and both exchanges use the same
Decision.**

- *Rule:* V10 applies when the join has a plain key pair. A key-only mark join whose pairs are all
  null-safe never answers null and is checked by V8 alone. The build is the join's right input,
  as for every `mark` join. (a) is the one signature difference co-partitioning allows: the build
  exchange routes nulls `to_all`, the probe exchange `hashed`, and every other field is equal.
  For (b), a zero count is evidence of emptiness only if the observation is complete. The value
  comes from an `Observe rows()` below the build exchange, with nothing between them that can
  change whether the input is empty (no `Filter` or `Limit`), merged into a global value.
- *Why:* with one key pair, a mark join's null and false answers depend on whether the whole build
  holds a null key and whether it is empty
  ([Mark joins need the whole build](03-exchanges.md#mark-joins-need-the-whole-build)). A join on
  several key pairs that include ordinary equality uses a broadcast or single build, which needs
  neither (a) nor (b). A decided join must be legal under every label it might take. This reasoning
  assumes a key-only predicate. Mark joins with an additional residual need a separate rule
  ([Join coverage](../reference/open-questions.md#17-join-coverage)).
- *Example:* `invalid_plan: V10: mark Join keys=[c_custkey == o_custkey] is co_partitioned, but it
  reads no global row count of its build input; observe rows() below x2, merge it to set1[4] with
  merge_to, and pass it with JoinOptions::with_build_rows.` Without (a):
  `invalid_plan: V10: mark Join is co_partitioned, but build exchange x2 routes null keys with
  NullRouting::hashed; use HashScheme::v1().with_nulls(NullRouting::to_all).`
- *Plan:* the fixed join reads the value next to its build side:

```text
Join mark keys=[c_custkey == o_custkey] build=right  build_rows<~s2  mode=co_partitioned(x1, x2)
```

**V11. `Union` and `Output` reject a mix of `replicated` and non-replicated inputs.**

- *Why:* the replicated input would appear once per worker next to the other input's single copy.
- *Example:* `invalid_plan: V11: Union input 1 is replicated(set1[4]) but input 0 is
  arbitrary(set1[4]).`

**V27. The input of a `Window` with keys is `single`, or `hashed` on a subset of the window keys.
The input of a `Window` without keys is `single`.**

- *Why:* a function's value for a row depends on the other rows of its window group, so a group's
  rows must be on one worker. Rows with null keys form a group like any other. Without keys, all
  rows are one group.
- *Example:* `invalid_plan: V27: Window ranking keys=[o_custkey] reads arbitrary(set1[4]); a
  window group's rows may be on several workers. Hash on the window keys first.` Without keys:
  `invalid_plan: V27: Window running order=[o_orderdate asc, o_orderkey asc] has no keys, so all
  rows are one window group, but its input is hashed(o_custkey) on set1[4]. Gather to one
  worker first.`

**V28. A hash exchange with `NullRouting::to_all` is read only by a `mark` join, as its build
input.**

- *Rule:* the exchange is itself the join's build input, which is its right input, with no node
  between them. When the build comes from another plan, the join reads the source port directly,
  and the source port's contract routes nulls `to_all`. A decided exchange with a `to_all`
  alternative counts as a `to_all` exchange. The rule holds on a set of size 1 as well. The builder
  call that reads the exchange reports the error.
- *Why:* `to_all` puts every row with a null key on every worker, which the build of a mark join
  needs ([Mark joins need the whole build](03-exchanges.md#mark-joins-need-the-whole-build)). Any
  other reader would see such a row once per worker: an aggregate would count it on each, a join
  would match or emit it on each, and a `Window` or a per-key `TopN` would compute its group on
  each.
- *Example:* `invalid_plan: V28: Aggregate final keys=[o_custkey] reads x1 hash(o_custkey)
  nulls=to_all; rows with a null key are on every worker. Only the build input of a mark join
  reads a to_all exchange; use NullRouting::hashed.`

### Runtime values and ordering (`Plan::create`)

**V12. A value edge between different sets, or from a non-global scope to another worker, passes
through a `ValueExchange`.**

- *Why:* a value lives on the worker that produced it. Moving it is communication, and
  communication is a node (rule 1). The engine chooses how the shares travel, directly or reduced
  as a tree.
- *Example:* `invalid_plan: V12: f1 is produced on set0[1] but RuntimeFilterApply [c_nationkey]
  runs on set1[4]; deliver it to set1[4] with merge_to.`

**V13. Merged filter partials share kinds, geometry (`fixed`, or `sized_by` the same global
statistic), hash, key domain and null rule.**

- *Why:* Bloom filters can only be ORed bit by bit, and in-lists only unioned, when every worker
  built them the same way.
- *Example:* `invalid_plan: V13: f1 is merged, but its geometry is sized_by s1, which is partial;
  each worker would size its own bit array. Merge s1 first.`

**V14. Global TopN, a global Limit (over sorted input or not) and an ordered Output sit on
`single`. A global per-key TopN sits on `single`, or on `hashed` on a subset of its keys.
`gather merge` input is sorted on its keys. `range` uses a global Boundaries on the same
keys.**

- *Why:* "the top 10" over four workers is 40 rows, and so is "the first 10 in order" of four
  sorted workers. "The top order per customer" is right only where all of a customer's rows are.
  A merge of unsorted streams is not sorted. Range partitions line up only when every worker uses
  the same splitters.
- *Example:* `invalid_plan: V14: Exchange x2 gather order=merge[o_orderdate asc] reads input that is
  not sorted on [o_orderdate asc]; add a Sort below it.`

**V15. A `Decide`, `ComputeBoundaries` or `AssignPartitions` reads a global value where it runs.
Every worker it controls must receive the corresponding result.**

- *Why:* every worker that uses a label, splitters or a partition-to-worker map must agree on
  its value. A `Decide` on a leader, a one-worker set, reads a value that is global
  there, and its `Decision` reaches the controlled set through a one-sender `ValueExchange`, which
  is global by construction.
- *Example:* `invalid_plan: V15: Decide threshold(s1.bytes) reads s1, which is partial on
  set1[4]; workers could pick different labels. Merge s1 to set1[4] with merge_to first.`

**V16. A `partial` filter is never applied.**

- *Why:* a partial filter knows only the keys its own worker saw, so it would drop rows whose match
  lives on another worker.
- *Example:* `invalid_plan: V16: RuntimeFilterApply [l_orderkey] <~ f1 uses a partial filter;
  merge it to set1[4] with merge_to first.`

**V17. A `partition(xK)` filter is applied only on the same set, to a relation `hashed` with xK's
signature on the corresponding columns, on the same worker.**

- *Why:* a partition filter is complete only for the keys of its own partition.
- *Example:* `invalid_plan: V17: runtime filter f1 has scope partition(x2), so it can only be
  applied on the same worker to rows hashed like x2; RuntimeFilterApply [l_orderkey] reads
  arbitrary(set1[4]) rows from Scan lineitem.`

**V18. A filter is applied only on the probe-side lineage of the join whose build feeds it. The
lineage passes only key-preserving nodes (Filter, Project that passes the filtered keys unchanged,
and Exchange of any mode, including decided exchanges), and the join type discards non-matching probe rows. A filter with a
key from a null-safe pair of that join has `NullKeys::pass`.**

- *Why:* dropping a row early is harmless only if the join would have dropped it anyway and the
  filtered column is the value the join compares. A plain pair discards a null key, but a
  null-safe pair can match it, so there the filter must pass it.
- *Example:* `invalid_plan: V18: f2 is applied on the probe side of Join left keys=[l_orderkey ==
  o_orderkey]; a left join keeps probe rows without a match, so filtering them changes the result.`
- *Example* (with a null-safe pair): `invalid_plan: V18: f1 has key o_custkey, the build side of
  the null-safe pair c_custkey <=> o_custkey, but discards rows with a null key; build it with
  RuntimeFilterSpec::with_null_keys(NullKeys::pass).`
- *Across plans:* for a filter that arrives through a value source, the applying plan checks the
  probe half: the lineage from the apply to the join, the join type and the null rule. The plan
  with the value sink checks the build half: the build sits on the lineage of a sink port, with
  only key-preserving nodes between them. The host pairs the value edge with the data edge
  ([Filters across plans](05-runtime-filters.md#filters-across-plans)).

### Exchanges and decisions (`Plan::create`)

**V19. `forward` has T = S. `gather` has |T| = 1. All alternatives of a decided exchange share T.**

- *Why:* forward moves nothing, a gather ends on one worker, and a decided exchange must deliver to
  the same workers under every label, so the plan runs the same nodes on the same workers whichever
  label wins.
- *Example:* `invalid_plan: V19: Exchange x2 gather -> set1[4] targets four workers; a gather goes
  to a set of size 1.`

**V20. Partitions decided by a Decision, or assigned by an Assignment, are used identically on both
sides of a co-partitioned join.**

- *Why:* the join pairs partition *p* with partition *p*, so both sides need the same number of
  partitions and must send partition *p* to the same worker. Both sides of a join over
  `Partitions::assigned_by(a1)` use the same `a1`.
- *Example:* `invalid_plan: V20: x1 uses partitions=<~d2 but x2 uses one_per_worker; a
  co-partitioned join needs the same decided partitions on both sides.`

**V26. A `Choose` has one arm per label of its Decision, all with the same schema. Its handles are
the Decision and one-sender deliveries of it, global together on every set that runs a node of any
arm. The Decision's inputs come from outside every arm, and a value made inside an arm is consumed
only inside it.**

- *Why:* every worker that might run an arm must know the label without asking anyone. An arm
  cannot wait for a decision that waits for it, and an arm that is not chosen never publishes a
  value. Each arm is checked as a plan of its own, and the facts above the `Choose` are the meet
  of the arms.
- *Example:* `invalid_plan: V26: Choose <~ d1 has an arm with Aggregate final on set1[4], but d1
  is global only on set0[1]; deliver it to set1[4] with merge_to and pass the delivery to choose.`

Two construction checks have no number. `Plan::create` rejects each with `invalid_plan`:

- **A shared node whose subtree contains an `Input`, a `volatile` node or an `effectful` node**,
  unless its consumers all sit in different arms of one `Choose`, so only the chosen arm reads it
  at run time. *Why:* the engine may recompute a shared node for each consumer instead of
  buffering it, and for such a subtree the two give different results
  ([Extension points](../reference/extension-points.md#shared-subplans)).
- **A join whose build side is `auto` while its mode is `broadcast_build` or `decided`.** *Why:*
  there the build side follows from the exchanges in the plan, so it is not local to one worker
  ([The build side](../part-1/07-aggregates-joins-and-ordering.md#the-build-side)).

### Engine support (`prepare`)

**V21. Every node, type, function and value kind is supported by this engine build, including types
that cross exchanges and ports.**

- *Why:* a valid plan can still ask for something this build cannot run. Reporting that before
  anything starts lets a host keep its own plan. The check covers a hash or range key whose type
  the hash scheme does not define
  ([Hash canonicalization in v1](../reference/extension-points.md#hash-canonicalization-in-v1)).
  A name unknown to the `Registry` used to build the plan fails earlier, at construction, with
  `invalid_plan`.
- *Example:* `unsupported: V21: Exchange x1 carries column customers distinct_state<int64>, which
  this build cannot send across an exchange; plan it as a two-level grouping.`

**V22. Registered scan kinds are implemented.**

- *Why:* a host-registered scan kind comes from the registry used to build the plan, but it runs
  only if this engine implements it.
- *Example:* `unsupported: V22: scan kind "warehouse.native" has no implementation in this engine.`

`prepare` accepts any valid plan and reports what this build or this context's GPUs cannot run as
`unsupported`, before anything starts:

```cpp
auto prepared = context.prepare(plan, Bindings::local());
if (!prepared && prepared.error().code == ErrorCode::unsupported) {
  std::cerr << prepared.error().message << "\n";   // keep the host's own plan
}
```
```rust
if let Err(PrepareError::Unsupported { message, .. }) = context.prepare(&plan, Bindings::local()) {
    eprintln!("{message}"); // keep the host's own plan
}
```

Sirius never replans or falls back. The host decides what to do with a plan Sirius cannot run.

### Bindings, sizes and ports (`Plan::create`, `prepare` and first contact)

**V23. Bindings place every worker of the plan on this context's GPUs, and every `Input` is
bound.**

- *Why:* a worker needs a GPU to run on, and an `Input` needs a source for its rows. A one-worker
  `Input` takes one source, and an `Input` on a larger set takes one source per worker, in worker
  index order, each with the `Input`'s schema. Bindings never name another process, so this check
  needs nothing outside this context.
- *Example:* `binding_mismatch: V23: Input "recent_orders" is not bound.` With the wrong number of
  sources: `binding_mismatch: V23: Input "events" on set1[4] has 3 sources; it needs one per
  worker.`

**V24. Each port's contract fits the plan around it.**

- *Why:* `ExchangeSpec` checks the schema and routing together. The constructor for each
  direction checks its claim. The following rules can all be checked locally:
  - a `SinkContract` requires the relation to have the schema in the spec, including state types.
    A `SourceContract` supplies that schema to the receiving relation.
  - a sink port's sender positions fit its edge: `first_sender` plus the size of its set is at
    most `senders`;
  - a hash source port receives at least one partition, each at most once, and no partition beyond
    the partition count;
  - a gather source port sits on a one-worker set;
  - a value source's key types match the keys of every apply that reads it, and a Bloom filter
    on a value port has a fixed geometry.
- *Example:* `invalid_plan: V24: ExchangeSink x1 is senders 6..9 of 8; its set has 4 workers,
  so first_sender is at most 4.`

**V25. At first contact the shared specs agree and the claims cover the data edge exactly.**

- *Why:* before rows cross, participants compare the schema (including state types), routing,
  sender count and [versions](../reference/extension-points.md#versioning). They must agree on
  the host's nonempty ordered list of distinct data receivers, including local ones. Broadcast sends to every
  listed port. Gather requires exactly one. Each sender position belongs to one sink and each
  hash partition to one source. A context can reject duplicate claims for the same execution
  and edge during preparation. First contact checks the whole edge.
- A disagreement gives `binding_mismatch`. A declared data peer that never responds gives
  `transport` at the first-contact deadline. Value ports compare their filter kind, geometry,
  key types, merge rule and sender count on contact. Each sender position on a value edge also
  has one owner across all contexts. A duplicate claim fails with `binding_mismatch`. Only a
  complete set of uniquely owned shares can prune rows. A missing share only disables pruning.
- *Example:* `binding_mismatch: V25: port x11 in plan "q7_join_side": this end has 4 partitions,
  sender 2 has 16.`

How a state type is defined and spelled for hosts outside Sirius is still
[open](../reference/open-questions.md#39-state-types-in-port-contracts),
so the state-type part of the comparison may change.

## What validation does not check

A broadcast of a huge table or a filter that prunes nothing passes validation. Transfer counts and
filter statistics in the execution report can help explain the cost. Validation also cannot infer
query intent. A per-worker `TopN 10` on four workers is a legal plan that may return 40 rows. If
the caller wanted the global top ten, its planner must add the final step on one worker.

Whether the files match the schemas and sizes a plan declares is not a plan property. By default
the engine checks each file when a worker opens it (`SourceCheck::at_open`). With
`PrepareOptions::defaults().with_source_check(SourceCheck::at_prepare)`, `prepare_with` checks
every bound file first, from its metadata. Both fail with `source_mismatch`. A field the plan
declares required must be `REQUIRED` in the Parquet footer
([The source check](../part-1/05-relations-and-plans.md#the-source-check),
[Checking sources early](../part-1/06-prepare-and-execute.md#checking-sources-early)).

Failures that appear only at run time, such as an I/O error, a device error the engine recovers
from, or a required value that fails, are `execution` errors with the worker and location they
happened at. A fatal device error makes the engine unavailable for the whole process: every later
call on a handle returns `runtime_unavailable` until the process restarts
([How long a context lives](../part-1/03-context-and-session.md#how-long-a-context-lives)).

A receiver checks a decision label when it receives a message on a decided exchange.
Each such message carries a digest of the chosen label. Deliveries of boundaries and partition
assignments carry a digest of the value. A mismatch fails the execution. [Decision agreement](06-adaptive-plans.md#why-every-worker-picks-the-same-label)
