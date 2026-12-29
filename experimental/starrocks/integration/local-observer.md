# Single-CN local Gather observer

The Linux adapter covers one query with a root receiver and one producer on one local
Exchange edge. It uses the four-file streaming fixture and a single scan coalescer.
It supports a direct batch or a chain of one-to-one projections at the receiver.
Other placements, reshaping, multi-CN, cancellation and general fault acceptance
are outside this adapter's scope.

The [same evidence verifier](local-evidence.md) runs after CN shutdown and
during offline replay. Only single-member deployment RPCs are supported.
The native build gate must allow the receiver to start while the producer is
held. A synchronous gate on the worker responsible for starting the receiver
can prevent progress. This test adapter cannot repair that scheduling dependency.

## Live run with an instrumented build

Follow the [harness setup and isolation instructions](README.md). Supply a compatible
CN and engine with the journal and blocking points below. The standard build does
not provide those hooks. An empty trace cannot establish acceptance. A missing
Exchange implementation can still produce the existing known-gap result.

```bash
run=experimental/starrocks/integration/test.sh
adapter="$PWD/experimental/starrocks/integration/local_observer.py"
profile=(--local-gather --scan-bytes 131072 --fe "$FE" --cn "$CN" --runs "$RUNS")
"$run" acceptance --case downstream-first --limits 1 "${profile[@]}"
for item in planning-overlap streaming-local downstream-first; do
    slots=2
    if [[ $item == downstream-first ]]; then slots=1; fi
    "$run" acceptance --case "$item" --limits "$slots" "${profile[@]}" --observer "$adapter"
done
"$run" acceptance --case downstream-first --limits 1 "${profile[@]}" --observer "$adapter" --hold-root-eos
```

Run the first command separately if your shell exits on errors. A baseline with
matching SQL but no observer is BLOCKED. The positive scan size controls
`sirius.operator_params.scan_task_batch_size` and is checked against actual split
requests. The limit stays at one for downstream-first. For negative controls
add `--allow-faults --abort-gate build` or `--allow-faults --abort-gate scan`.
Both must fail. An injected disconnect never sends a release. Check the failed
run with `inspect_local --expect-abort build` or `--expect-abort scan` as
described in the [replay instructions](local-evidence.md).

The local profile uses one GPU with 2 GiB of device space, 4 GiB of host
space and four scan threads. The CN process mapping is saved in `cn.maps`.
Smoke and observer-free controls also execute the probe. These prove SQL
and process reuse only. After an injected disconnect the runner waits for
retirement and settlement before the probe, checks cleanup after shutdown
and preserves the original query failure.

## Adapter and native boundary

Only an explicit selection of this adapter arms `SIRIUS_LOCAL_OBSERVER` in the CN.
The CN starts first. The foreground process opens a fresh journal, normalized log
and Unix socket inside the private run directory before publishing `observer-ready`.
Native writers append one complete `rust THREAD PHASE ...` or `cpp THREAD PHASE ...`
line at the actual operation and mark `observer.failed` on loss. The adapter checks
the socket peer against the CN PID and UID. It consumes records in file order and
answers a newline-terminated request with one `+` byte only at the indicated boundary.

| Request | Blocked native action | Evidence for release and resumption |
| --- | --- | --- |
| `build QUERY RECEIVER` | Producer build | The receiver has handed off, written its dispatch reply and entered the input wait in a live window. The CN confirms `build_gate ... true` before building. |
| `scan` | Second scan split | Sequence zero on the bound edge has reached the collector through enqueue, pull and any one-to-one projections. Only the last output may be collected. Both windows must still be live with no EOS. The CN confirms `scan_gate true` and allows the second split before producing more batches. |
| `eos RECEIVER` | Optional root EOS return | The producer finished exactly once, both reports settled, the query drained and retired, and the final fetch was observed. Batch identities, contiguous sequence coverage and total rows must match before the ACK. The CN confirms `eos_gate`. Only `--hold-root-eos` requests this delay. |

The same parser checks deployments, native record shapes and the cumulative
row count of released splits before acknowledging a gate and during replay.
A pending split cannot supply rows to batches produced before its release.

Both gates require distinct backend numbers and the configured coordinator
for the registered pair, including a sender rejected before it gets a plan.
The request role identifies the receiver even if its build record is still
pending. The gate waits for that build and rejects a different target.
The receiver plan must describe an unordered Gather before build release.
The inbox must publish EOS before a successful receiver window ends.
The sender completion marker may follow that receiver window.
The receiver, sender and probe each require a single leaf with no node limit.
After native confirmation, worker 1 must target that same input. Check
the stream partition and sink layout before releasing the second split.
A build disconnect
waits for the same receiver reply and input wait as an ordinary release.
A scan disconnect requires two live windows and a pending second split.
It can precede the first collection. The observer records the exact decision
prefix and sends no ACK for that gate. Before attempting reuse the runner
checks the client exception against the tagged statement's FE diagnostic
and any reported SQL line number. Neither fault can publish a result.
The captured stdout must be empty apart from whitespace.
Every accepted member must report the
original failure. A rejected CLI version query must both retire and reply,
including when the CLI starts the reuse probe. Its idle flag is global and
can be false during an overlapping measured window or after an initial
build proves a live permit before the first open. The measured query
must finish idle. Before reuse, verify the primary XML against the tagged
SELECT and its input. Check the probe XML against its own FILES statement
before publishing a successful probe. At probe EOF the runner rechecks
the journal size and failure marker. An observed probe stays in `PENDING`
until the CN stops. Only a successful check of the entire closed journal
can publish `PASS`. Offline replay rejects pending evidence. The closed
journal and offline replay use the same checks. New runs record the evidence version and gate
configuration in the manifest. Legacy replay is an explicit offline option.

Only LF terminates a record online and in replay. Check the single probe
backend number (zero) and never share a native generation across queries.
The observer defers a reply if a partial record is pending or the journal grew
while it checked the request. It checks the failure marker again before sending.
The file and socket do not share a lock. A native close can still race the last
check and the write. The native caller must synchronize resumption with closure
to eliminate that race. The verifier also checks both windows at scan confirmation.

[The decoder](local_trace.py) binds the inner Thrift query and instance IDs to
the plan, sender, destination, coordinator, worker, generation and execution window.
A registration, RPC outcome or queued task cannot supply a successful handoff or
response write. Only a successful final `sent` after the Thrift flush emits a logical
`report` with boolean `done` and `sent`. Matching physical retries remain in the raw
journal and `observations.json`. A second decision or a changed identity fails.
The adapter requires terminal delivery bookkeeping to settle before exit, even
if `clients-done` arrives first. The watchdog bounds missing evidence.

After the client exits the observer drains late reports and records the exact
number of journal bytes it consumed. The runner requires this boundary to be
unchanged before it sends a separate three-row query on the same CN. It waits
for the new attempt to finish, retire, settle its own report and return EOS.
The runner stops the cluster before the final verification of the entire journal, including the probe
tail. A delayed primary event on either side of the boundary fails acceptance.
