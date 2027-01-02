# Task Creator

A scheduling request asks which operator can make progress. It may lead to work on an
upstream pipeline, several tasks on the requested pipeline, or no task at all. The
[task creator](../../src/creator/task_creator.cpp) finds that work and claims its input.
The [scheduler and executor](pipeline-execution.md) place and run the resulting tasks.

## Finding work

Starting every scan at once can fill memory with data that downstream operators cannot
use yet. The scheduler starts with the first [schedulable source](../../src/planner/query.cpp)
and follows demand upstream. A plan without a table scan needs that initial request too.
A `VALUES` clause, a generator or a streaming input can supply the first task.

The internal look-ahead policy can warm another source when the scheduler runs out of
work. Each speculative request creates at most one task to bound how much input it claims.

An operator's `get_next_task_hint()` guides the search. A `READY` hint names the operator
to ask for input. A `WAITING_FOR_INPUT_DATA` hint can point to an upstream producer.
If there is no hint or no producer to follow, the search stops.

An externally driven source must arrange its own wake-up. For example, the
[streaming source](../../src/op/sirius_physical_streaming_source.cpp) schedules itself
when data arrives and rechecks pipeline completion when the stream ends. An empty
stream needs that second callback because no task will ever complete to trigger the check.

The [base operator](../../src/op/sirius_physical_operator.cpp) respects full barriers
even when input batches are already available. A consumer that needs the complete
producer result must wait for producer completion. A partial barrier allows overlap.
A dependency-only port can impose ordering without supplying a batch.

**Checking readiness can change state.** A hash join can discard batches it no longer
needs while answering a hint. If the search finds no work, the creator rechecks the
status of every pipeline it visited. An upstream pipeline may have just lost its last
buffered batch after all its tasks completed. No later task completion will wake it.

## What an operator must guarantee

An operator's readiness hint must agree with what `get_next_task_input_data()` can
claim and how `all_ports_empty()` accounts for pending work. A null input or an empty
batch list in `pipelineable_operator_data` ends the current creation loop. Other input
types can describe work without a batch. For example, a [scan](../../src/op/scan/sirius_gpu_scan_operator_data.hpp)
can supply a read descriptor.

- **One result on empty input.** An [ungrouped aggregate merge](../../src/op/sirius_physical_ungrouped_aggregate.cpp)
  must produce a row even if it receives no batches. Its hint reserves the sole task.
  `all_ports_empty()` stays false until the handoff. With zero batches the operator
  hands out an input-free descriptor so the creator still registers the task.
- **A complete partition.** [CONCAT](../../src/op/sirius_physical_concat.cpp) uses the
  same grouping rule for readiness and input selection. A consumer that needs a whole
  partition must choose that policy before the first successful claim. Once a partial
  group has left the operator, switching modes cannot recover it.
- **Incremental joins.** The [batch-pair schedule](../../src/op/join_cross_schedule.hpp)
  lets a join start before both inputs finish. A batch that has paired with every batch
  seen so far may still have future partners. Keep it until the opposite side of its
  partition is complete and all required pairs and slices have been claimed. If that
  side produced no batches, keep the survivor for an [orphan task](../../src/op/join_cross_schedule.cpp)
  after both producers finish. Discarding it could lose unmatched rows.
- **Queued probes.** A [hash join](../../src/op/sirius_physical_hash_join.cpp) in
  `BUILD_PROBE` mode builds the table and probes the first batch in one task. A request
  for a later batch can reach the join while the table is still being built. After
  publishing `BUILT`, the build task schedules the join again if its partition has
  queued probes. Batches arriving after this check bring their own requests.
- **Recorded matches.** For a [hash join that records matches](operators.md#partial-barrier-scheduling-standard--mixed_join),
  claiming the last pair is too early to decide which rows are unmatched. A recorded
  batch stays available until the opposite side of its partition is complete and all
  its pairs have finished updating the match record. If a pair task makes the batch
  ready for its final pass, that task schedules the join again. Once both inputs
  close, there may be no other wake-up.
- **One merge task per partition at a time.** A [one-shot merge](../../src/op/sirius_physical_merge_sort.cpp)
  claims a whole partition. A windowed merge leaves its batches in the repository and
  plans the next task from the last committed cursors. The hint stays ready only while
  some partition can start a task. If every remaining partition has a task in flight
  or is waiting for another partition to release its window budget, the next commit
  schedules the merge again when work becomes available.
- **An external wake-up.** In a [distributed sort](../../src/op/sirius_physical_sort_sample.cpp),
  even a worker with no rows must share a sample because its peers are waiting for it.
  The input batches remain spillable while the workers exchange samples. Between sharing
  and computing boundaries, the operator can have buffered input and no runnable task.
  The exchange must wake the pipeline on both success and failure. Holding a creation
  worker until the other samples arrive would tie up a bounded pool.

### ORDER_BY

A per-batch sort runs in its producer's pipeline. A [coalescing sort](../../src/op/sirius_physical_order.cpp)
starts a pipeline and uses `plan_next_run` for both the readiness hint and the input claim.
It can claim a full group, or the last partial group after the producer finishes, only when
the group's GPU has room to sort another run. The claim counts the group's bytes against
that GPU until the task finishes. If every batch in a group has spilled, the claim counts
against all GPUs until the task starts, then only against the GPU sorting the group.
If the producer has finished and the GPU is busy, the sort task that frees capacity
schedules the operator again.

### Input backlog

Before claiming input under the creation guard, the creator calls `input_backlogged(port_id)`
on the consumers of the pipeline's sink. If any consumer reports a backlog, the loop
stops. The consumer must schedule itself when its own task finishes. That request can
then follow the hints back to the producer and restart it.

With `sort_input_backpressure`, a coalescing `ORDER_BY` bounds unsorted input and
`SORT_SAMPLE` bounds sorted runs waiting for partitioning. Both count buffered batches
and estimate the input from unfinished producer tasks at the average batch size.
Neither holds back a finished producer. The limit must leave enough input for a task
to run and wake the producer. For that reason, `ORDER_BY` allows enough bytes to fill
a group and `SORT_SAMPLE` waits until it has boundaries before reporting a backlog.
Distributed `SORT_SAMPLE` does not apply this limit.

### Pipeline order

A source can also request earlier dispatch with `runs_ahead_of_producer()`.
For a chain of such sources with one producer each, `compute_pipeline_priorities()`
redistributes the chain's existing priorities from the last consumer back to the first
producer. Other pipelines keep their priorities. A source with multiple producers keeps
its original order.

For a coalescing sort with backpressure, the scheduler therefore favors
`[SORT_SAMPLE, SORT_PARTITION]` over `[ORDER_BY, SORT_KEY_SAMPLE]`, and both over the
pipeline ending in `PASSTHROUGH_SINK`.

## When a pipeline can finish

Consider a worker taking the last batch just as the previous task completes. The input
now looks empty and the task counts match, but the worker has yet to register the new
task. Finalizing here would let downstream consumers observe an incomplete result.

The [pipeline's creation guard](../../src/pipeline/sirius_pipeline.cpp) serializes input
claims and defers finalization across that gap. It leaves the status mutex free while
a source waits for input, so existing tasks can complete. The creator registers the
task before releasing the guard and dispatches it afterwards.

Releasing the guard alone does not reconsider completion. Every normal exit from the
creation loop calls `update_pipeline_status(false)`, including when the source returns
no input. For example, a scan connector can close after its last task completes. The
recheck observes that the connector is now both closed and drained.

An empty repository can be a gap between batches. The base `all_ports_empty()` checks
only the current contents. For ordinary completion the pipeline checks both its source
(if present) and its first operator, or the sink if there are no operators. Each must
report that its upstream pipelines have finished and its inputs are empty.

An exhausted limit can bypass those input checks. In either case all created tasks
must finish, and the pipeline publishes completion only after successful finalization.

## GPU placement

Adaptive partitioning requires a [shared layout decision](../../src/op/partition/partition_exchange.hpp)
before any router claims data. A hint can direct work toward the sizing input while
the decision is pending. Choosing layouts independently could send matching rows to
different partitions.

When a join keeps device-local build state, probes must run on the GPU that owns it.
A hash join that records matches needs a fixed GPU per partition, even if there is
only one partition, because its tasks share a device-local match record. The consumer
chooses a placement from the query's admitted GPUs and the partition emitter stamps
it on the input. The creator honors that placement ahead of locality. The
[executor](../../src/pipeline/gpu_pipeline_executor.cpp) preserves the device when
rebuilding task state for a retry. Otherwise a retried task could access a
hash table or match record from the wrong GPU.

For unpinned work, the creator can use [data locality](multi-gpu-architecture.md).
The scheduler treats a device preference as binding, but may send an unpreferred task
to any available executor. The [admission clamp](../../src/creator/admission_clamp.hpp)
therefore also assigns unpreferred tasks when the query can use only a subset of GPUs.
With all GPUs available, leaving such tasks unpinned preserves scheduling flexibility.

## Query lifetime

Operator IDs can repeat across queries. The creator must publish each query's operator
state before a streaming source can schedule work. Otherwise a worker could claim a
batch and then find no state with which to create its task.

Removing queued requests cannot stop a request already held by the manager or a
running worker. Their work leases protect the plan while they use it.
[Query retirement](query-lifecycle.md) waits for those leases before releasing creator
state, including the look-ahead queue, so other queries can continue using the shared
creator.
