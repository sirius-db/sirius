# Replay single-CN Gather evidence

Replay a saved run from the repository root. Keep the original directory name
and its manifest, client statements, XML, DuckDB references, observer logs,
CN plan dumps and probe evidence. No FE, CN, or GPU is required.

```bash
module=experimental.starrocks.integration.inspect_local
pixi run python -m "$module" "$RUN"
pixi run python -m "$module" --require-fe-ack "$RUN" "$OTHER_RUN"
pixi run python -m "$module" --expect-abort scan "$SCAN_FAILURE"
pixi run python -m "$module" --expect-abort build "$BUILD_FAILURE"
experimental/starrocks/integration/test.sh self-test
```

[The verifier](local_evidence.py) checks the tagged SQL against the saved DuckDB
multiset and applies the [harness contract](evidence.py) to normalized events.
A successful check also requires the original journal, gate offsets, raw plan
identities, and reuse query. The previous `--raw` flag is accepted for compatibility.
The verifier never fills in missing events or changes the stored verdict.
For both the primary and the probe it checks the generated SELECT, the original
absolute file path, and the MySQL XML resultset's statement attribute. The
primary statement also carries the run tag. Both historical forms of the
FILES separator and an optional trailing semicolon are accepted. Matching
rows from another run do not establish that this query returned them.

- This profile supports two members on one local edge. Each deployment RPC
  must carry one member, including a one-element batch. A multi-member RPC
  cannot supply the separate receiver reply this build gate requires.
  Match each request and registration to its RPC before treating a
  scan-free metadata query as unrelated to either measured query.
- The receiver and producer use two windows on one logical query permit.
  The window count can reach two even with one slot. The producer's build
  snapshot must also confirm shared admission. Each member binds one native
  object and its window must end on that object. Addresses can be reused
  across attempts. A native bind can precede or follow registry handoff,
  but must follow the verified build. A pending bind grants no execution
  rights. Only the matching handoff confirms it. A failed submission can
  discard it only via a matching rejection. Handoff precedes a successful
  RPC outcome, which precedes the physical reply. The window may open
  before or after the reply once the native binding is confirmed.
- The CLI may also issue a scan-free version query. For this CN profile
  it must use the configured coordinator, have no dependencies and fail
  planning on the unsupported metadata node (19). Match the rejection and
  reply even if delivery races retirement. Check both journals. A busy
  runtime at auxiliary finish requires either a live measured window or
  a measured initial build that already held the permit before the first
  window opened. A registration alone cannot prove overlap. The measured
  query must still finish globally idle. Each native generation belongs to
  one query across both journals, including rejected metadata requests.
  Different members of the same query share its generation.
- A successful receiver must see EOS published to its inbox before its
  window ends. It may finish before the producer returns from publishing
  EOS. The producer must then confirm completion exactly once before its
  own window ends. A missing or repeated confirmation blocks the root
  EOS gate and reuse. Check the full set of generated, published and
  collected batches, sequence coverage and total rows before that gate.
- Both members must join before the Exchange drains. The third drain field
  is a cumulative completion counter. Attempt identity comes from deployment
  and window bindings. A successful return of the permit makes the counter
  positive. This capture does not establish a counter delta. A successful
  fetch requires a finished query, but may race the retirement log written
  after result publication.
- Only a completed Thrift flush establishes a logical report. The journal keeps
  physical retries. Each decision needs a positive, unique native ticket
  serial across the measured query and reuse attempt on this CN. Retries
  keep the original serial. Allocation order need not match log order within a
  phase. Once the primary phase has ended, the probe's RPC IDs, generations,
  windows and report serials must each exceed their own earlier maximum,
  including IDs reserved by rejected requests. Gaps are allowed.
  The optional `--require-fe-ack` additionally requires a
  successful FE response for each member of the primary query.
- The four-file fixture preserves rows through the single edge, including
  one-to-one receiver projections. Each projection replaces the current
  batch. Only its latest output may be projected again or collected.
  No branches or projections after collection are supported.
  Generated, collected, MySQL and DuckDB
  counts must agree. Production follows the first scan release and further
  production requires the second release, without assuming one batch per
  split. At every production record the cumulative generated row count
  must fit in the splits already released. A pending request contributes
  no rows until its matching release. The probe uses its own plan, attempt, fresh window,
  three rows and terminal evidence on the same CN and runtime. Its only
  instance has FE backend number zero. Read each
  input from the broker range descriptor used by the translator. A matching
  FILES property cannot substitute for the actual scan ranges. This fixture
  requires a single Exchange node matching the sender map and destination,
  one sender at slot zero on worker 1, and a sender count of one if present.
  Allow unpartitioned or single-target hash transfers with matching partition
  types. Each of the three fixed plans must have exactly one leaf with
  no active node limit, including the probe. Reject merge, sorting, nonzero offset, output column selection and
  active sink limits. The receiver and probe use MySQL text result sinks.
  Both queries require broker Parquet descriptors on the scan side, with one
  file scan node and complete, non-overlapping coverage of
  each declared file on that node. Empty placeholders contribute no bytes.
  Incremental and per-driver assignments are outside this profile. Planning
  may precede admission. Opening a window always needs a live permit.
- `--expect-abort` verifies an original FAIL using the specific injected
  disconnect, native failure record and matching FE error 1064 (HY000)
  in both MySQL stderr and the stored failure. Both injected failures
  precede result publication. Require the captured stdout file to be
  empty apart from optional whitespace. Any diagnostic line number
  must identify the tagged SQL statement. The check requires cancellation,
  rejection of any unaccepted deployment, delivery and settlement for
  accepted members, a clean drain, failed idle finish, retirement and reuse.
  The registry rejects pending submissions before cancellation. Their RPC
  replies can lag. A failed query cannot join successfully. Every accepted
  member reports the original error (6). Only explicit pre-gate replay
  permits the receiver to report peer cancellation (1) with the same cause.
  Older captures can contain
  late cleanup after the probe client starts, but it must finish before the
  first new RPC. An FE response of 31 is not an acknowledgement. Replay never
  converts that run to a successful query.

A third deployment for the primary or a second deployment for the probe
is invalid as soon as its RPC arrives. Rejected auxiliary requests are
tracked separately. Native unsigned fields use canonical decimal spelling.
Admission window IDs must be in the range 1 through 2147483647.
The EOS sequence placeholder is zero. Check the entire reply, including
the loopback peer and optional correlation ID, and the complete response
status and error list. Never infer delivery from a prefix of a record.

Native records, normalized events and gate logs use LF only. Partial
records wait for completion online and fail in sealed files. CR, CRLF
and other line separators cannot stand in for LF during replay.

The current adapter records both byte and record counts. For a disconnect
these identify the exact decision prefix, which must match the normalized
events. Recheck authorization at the native failure record. A prior rejection,
closed window or later handoff invalidates the control. On failure, each
member's decision follows cancellation and closes its own execution interval.
The other member may finish work already in flight. All decisions precede
drain, including on success. The probe must decide before its idle finish.
Physical delivery may settle later. The reuse query must have a fresh deployment
RPC, query and member, even relative to rejected requests, and the exact probe
path.

New observed runs declare `local_observer_version: 1` and save both gate options
and fault authorization. Unversioned runs also require exact byte boundaries
by default. Use `--legacy` only for known archives predating both gate options.
For those archives the record count can stand in for a missing byte count.
For an old disconnect without a decision snapshot, also pass `--expect-abort`
to identify the environment-selected gate. This cannot prove the original
decision byte offset or fault authorization. Online validation never enables
this compatibility mode.

For an observer-free baseline, replay checks the original BLOCKED verdict,
the primary result and the saved probe rows, XML and CN process ID. A failed
or missing probe fails replay. Missing events cannot downgrade an original
failure to BLOCKED. SQL alone cannot establish timing.

Exit 0 means every requested check succeeded. Blocked evidence exits 3 and
a failed check exits 1. A failure takes precedence across multiple archives.
