# Distributed Sirius: running one query across GPUs

Sirius can run one SQL query across several processes, one per GPU, on one host or several.
Every worker runs the same SQL. Each scans its own share of each table, and the plan moves rows
between workers with two operators, `EXCHANGE_SINK` and `EXCHANGE_SOURCE`, over
[NIXL](https://github.com/ai-dynamo/nixl). Worker 0 returns the query's result.

```sql
LOAD 'sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension';
SET enable_duckdb_fallback = false;
SET sirius_exchange_peers = '10.0.0.1:27000,10.0.0.2:27000,10.0.0.3:27000,10.0.0.4:27000';
SET sirius_exchange_worker = 2;          -- this process's position in the list
CREATE VIEW lineitem AS SELECT * FROM read_parquet('/data/tpch_sf1000/lineitem/*.parquet');
SELECT ...;                               -- the same statement on every worker
```

Without `sirius_exchange_peers`, nothing here applies and queries run in one process as before.

To set up the workers, the [gateway](distributed-gateway.md) and a client on several machines, see
the [distributed quick start](distributed-quickstart.md). The gateway forwards each statement to
every worker, and for a read has worker 0 decide the distributed plan for all of them. It does
not cut the plan into stages or schedule them: see
[What the coordinator does, and what it leaves to the workers](distributed-gateway.md#what-the-coordinator-does-and-what-it-leaves-to-the-workers).

## Contents

- [How a query runs](#how-a-query-runs)
- [Layers](#layers)
- [The plan rewrite](#the-plan-rewrite)
- [Dynamic filters across workers](#dynamic-filters-across-workers)
- [Settings and build](#settings-and-build)
- [Running TPC-H Q12 on 4 GPUs](#running-tpc-h-q12-on-4-gpus)
- [Limits](#limits)
- [Tests](#tests)
- [Files](#files)

## How a query runs

TPC-H Q12 on 4 workers: a join of `orders` and `lineitem`, a group-by on `l_shipmode`, and an
`ORDER BY`.

```mermaid
flowchart BT
    LS["GPU_SCAN lineitem<br/>(worker's files) → FILTER"] --> LX["EXCHANGE hash(l_orderkey)"]
    LX --> LB["PARTITION → CONCAT (build)"]
    OS["GPU_SCAN orders<br/>(worker's files) → DYNAMIC_FILTER"] --> OX["EXCHANGE hash(o_orderkey)"]
    OX --> OP["PARTITION → CONCAT (probe)"]
    LB --> J["HASH_JOIN → PROJECTION → HASH_GROUP_BY"]
    OP --> J
    LB -. "Bloom, ORed across workers" .-> OS
    J --> GX["EXCHANGE hash(l_shipmode)"]
    GX --> M["PARTITION → MERGE_GROUP_BY → ORDER_BY → SORT_KEY_SAMPLE"]
    M --> SS["SORT_SAMPLE<br/>(samples gathered: same boundaries everywhere)"]
    SS --> RX["EXCHANGE range"]
    RX --> SP["SORT_PARTITION → MERGE_SORT"]
    SP --> FX["EXCHANGE gather → worker 0, ordered by worker"]
    FX --> RC["RESULT_COLLECTOR (worker 0)"]
```

Each `EXCHANGE` box is an `EXCHANGE_SOURCE` whose child is an `EXCHANGE_SINK` of the same stream.
The sink ends its producer's pipeline; the source starts the consumer's.

## Layers

From the bottom up. Each layer is tested without the ones above it.

### Wire format (`src/exchange/wire.*`, `batch_io.*`)

A batch travels as one logical byte stream, cut into frames. Each column's buffers (null mask,
data, and for `STRING` the offsets child) sit at the offsets cuCascade's `column_metadata` gives,
256-byte aligned. That is the layout the host tier keeps its tables in, so one set of frames can
land on the GPU or in host blocks. The header (rows, stream bytes, column metadata) travels in
the first frame's notification and is checked before anything is allocated. Columns are
fixed-width or `STRING`.

- `outgoing_batch` holds a GPU batch read-only, so it cannot spill mid-send. It copies a sliced
  table first, and copies any stream range into a frame with one batched copy.
- `incoming_batch` lands a batch without waiting: on the GPU if a reservation is free now, else
  in host blocks, else it refuses. It then seals the frames into a GPU or host `data_batch`.

### Transport (`src/exchange/transport.*`, `messages.*`, `fabric.hpp`)

Each worker has a send ring and a receive ring. Both are fixed-size frames in one device region,
and they are the only memory NIXL registers. The region comes from `cuMemCreate` with a fabric
handle where the GPU and driver allow it (see [NVLink between nodes](#nvlink-between-nodes-mnnvl)),
else from `cudaMalloc`. It is never pool memory: UCX `cuda_ipc` cannot export stream-ordered
allocations, and a pool block could be reused while a peer's write into it is still landing.

- **Writes.** One write covers as many consecutive frames as the sender holds consecutive send
  frames and credits for, up to half of the smaller of a peer's credits and the send frames, so
  two writes to a peer can be in flight.
  NVLink between nodes needs large writes: one write at a time moves about 450 GB/s at 16 MB,
  700 at 128 MB and 770 at 1 GB, because each write costs about 15 µs.

- **Credits.** The receive ring is split evenly among the peers at start. A sender writes only
  into the frames it holds, and gets each one back once the receiver has copied it out. There is
  no lane set-up and no grant.
- **Landing.** With no room on the GPU or host, a batch's frames stay in the ring, holding their
  credits. That stops the peer until room appears.
- **End of stream** carries the batch count, so frames, ends and credits may arrive in any order.
  A frame that arrives before its batch's header waits for it.
- **Fail-stop.** If the running transport detects a failed write, a malformed notification,
  a peer's error or a stall past the timeout, it tries to notify every peer and calls `on_error` once.
- **Stop.** A batch counts as sent once its last frame is posted. At shutdown the transport
  sends queued ends and aborts, then polls posted writes for up to `stop_timeout` (10 s by
  default). While waiting, it also polls its receive agent so peers can finish direct writes
  into its ring during simultaneous shutdown. It drops batches with unposted frames.
  For same-host staging, polling a completed copy
  sends the notification that tells the peer to read its mirror. For a TCP lane, the fabric
  reports the write as done when it queues the copied frame for the lane thread. A network
  write that fails after the transport exits can therefore go unreported.

  If polling detects a failure or a write is still pending at the deadline, the transport
  tries to notify every peer. NIXL teardown can drop a queued error notification, so a peer
  waiting for the missing batch can still reach its stall timeout.
  [Issue #2729](https://github.com/sirius-db/sirius/issues/2729) tracks this notification loss.
- **Threading.** One engine thread owns the fabric, the rings' free lists and every landing. It
  polls CUDA events instead of synchronizing. A batch sent to the worker itself is handed over
  without a copy.

A `fabric` is what the transport needs from NIXL: one-sided writes into a peer's receive ring,
whose notification arrives only once the bytes have landed, plus plain notifications. Tests use
an in-process loopback fabric that can deliver notifications late and shuffled, and can fail
writes.

### NIXL fabric (`src/exchange/nixl_fabric.*`)

Each worker's NIXL agent serves its metadata from a listener thread on the worker's port. At start a
worker:

1. registers both rings with the UCX backend;
2. fetches every peer's metadata;
3. sends each peer a hello naming its receive ring's address, size and device.

It returns once every peer's metadata covers that ring. The listener serves metadata before the
rings are registered, so a peer fetched too early is fetched again. After the hello, everything
is a NIXL write or a notification. There is no TCP or RPC channel of our own. Between GPUs on one
host, UCX picks `cuda_ipc` zero-copy.

**Host staging.** `cuda_ipc` needs peer access between the two GPUs. Where there is none (GPUs
under different PCIe switches, which `nvidia-smi topo -p2p r` shows as `NS`), UCX falls back to
staging through the host over TCP, at about 1 GB/s. So a worker also keeps a pinned mirror of its
receive ring in POSIX shared memory (`/dev/shm/sirius-exchange-<pid>-<worker>`) when NVML reports a
GPU on its host without peer access to its own, and its hello carries its PID (0 without a
mirror) and its GPU's PCI bus id. If `auto` cannot create the mirror (a small `/dev/shm`), the
worker logs a warning and goes on without one; a peer that must stage to it then fails to connect,
saying so. For a peer whose GPU NVML reports without peer read and
write access, a write is one device-to-host copy into that peer's mirror, then a notification
naming the offset and size; the peer copies the bytes host-to-device into its receive ring and
only then passes the write's own notification to the transport. Credits are unchanged: a mirror
frame is reused only after the transport has copied its receive frame out.
`auto` also stages a same-host peer on another GPU when more than two workers share the host (workers
listed under one host name in `sirius_exchange_peers`), its own GPU has no NVLink (NVML's link
states) and the peer keeps a mirror, as a worker on such a host and GPU does. Direct writes among
many GPUs share the host's PCIe links (8 RTX PRO 6000 on one host, every worker to every other: 6.3
GB/s per GPU direct, 24.2 through the mirrors), and among four they stopped GPFS reads on a host
whose storage NICs sit on the GPUs' PCIe switches. The bound is set by that stall: the four GPUs
of one socket there move 32 GB/s per GPU direct and 24 staged. Two workers on a host write each
other directly (48 GB/s each way there), and so, where the two GPUs have peer access, does a worker
whose peer has no mirror or whose mirror it cannot map.
`SET sirius_exchange_host_staging = 'always'` (or `'never'`) overrides the choice (default `auto`). Each worker logs
its path to every peer at start. Staging maps the peer's mirror from this host's `/dev/shm`, so it
works only between workers on one host that share `/dev/shm`; workers in separate IPC namespaces on one
host need `never`. A worker that crashes or is killed leaves its mirror in `/dev/shm`, as the workers
of a `sirius_slurm.sbatch` job do when it ends; the launchers in `scripts/` remove mirrors whose
worker is gone before they start. A worker holds a file lock on its mirror, so a launcher in
another PID namespace, which does not see the worker's process, leaves the mirror too.

**TCP lanes.** Between hosts, UCX's TCP transport moves host memory directly but emulates a put of
GPU memory, at about 0.2 GB/s, and one TCP connection is bound by the core that copies its socket.
The hello therefore also carries the host's kernel boot id, and with `auto` a worker reaches a peer
with another boot id, which the NVLink fabric does not reach (below), over *lanes*: extra NIXL agents, each with its own UCX worker, connection and
thread, pinned to the CPUs NVML places next to the GPU. A lane's metadata travels in a notification
of the main agent, so lanes need no listener ports. A lane initiates its own writes, into the
peer's lane of the same number, not through the writer agent. Each lane owns pinned send slots of
one frame, so the transport sends such a peer one frame per write instead of a run of frames.
A write copies the frame device-to-host into a free slot (the send frame is then free), and the
lane thread writes the slot into the peer's receive mirror; the peer lands it as a host-staged
write. A worker makes its mirror, if it has none yet, when it first chooses this path for a peer.
`sirius_exchange_tcp_lanes` sets the lanes per worker (default 16 shared by the workers on the host,
at least 2), and `sirius_exchange_recv_frames_per_peer` the frames a peer may have in flight (a
lane carries one). Every worker must use the same `sirius_exchange_host_staging` and
`sirius_exchange_mnnvl`; a worker offered
lanes by a peer it reaches another way fails to connect, saying so. On two GB200 nodes over one
200 Gb/s port (`[nixl_bandwidth]`, 16 receive frames per peer), 1+1 workers with 16 lanes moved
19.0 GB/s each way instead of 0.19, and 4+4 workers with 4 lanes about 10 GB/s per worker, 23 GB/s
across the link each way; raw TCP reaches 24.75 there. These figures are from the branch the
lanes were ported from, with UCX `tcp` on bond0. On this code, two GB200 nodes with 4 workers each
and 4 lanes per worker moved 8.9 GB/s per worker over `tcp` on bond0 (8 receive frames per peer, 20
GB/s across the link each way), and 33 to 38 GB/s per worker with the lanes on the rail NICs
(`SIRIUS_UCX_RAILS=1`), where UCX carries them over RDMA.

On a cluster with RDMA between hosts and no fabric memory, set
`sirius_exchange_host_staging = 'never'`: direct NIXL writes over the RDMA NICs are faster than
lanes there, and `auto` does not yet tell such a cluster from one with TCP only. The launch
scripts set `never` for the gateway's workers when `SIRIUS_UCX_RAILS=1` puts UCX on the rail
NICs, unless `SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING` is set. A lane is a UCX connection, so on
the rails it is RDMA of the host copy, not TCP. On two GB200 nodes with 4 workers each, the fabric
off (`[nixl_bandwidth]`, every worker to every other), `never` moved 64.8 GB/s per worker and `auto`
33.0; with all traffic across the link both ways (`[nixl_pairs]`, 4 pairs) 380 GB/s against 277.
One way only, `never` was 2 to 27% slower, and TPC-H at SF3000 ran the same with both (73.0
and 73.7 s warm).

### NVLink between nodes (MNNVL)

On GB200 NVL systems, GPUs on different nodes of one NVLink domain reach each other's memory over
NVLink, at up to about 780 GB/s each way per GPU pair, against about 98 GB/s over the RDMA rails.
UCX `cuda_ipc` does this through the IMEX daemon, but only for memory with a fabric handle
(`CU_MEM_HANDLE_TYPE_FABRIC`). Plain `cudaMalloc` memory has only a legacy IPC handle, and UCX then
moves it over the network without a word. So with `sirius_exchange_mnnvl` at `auto` (the default)
or `require`, a worker allocates both rings with `cuMemCreate` and a fabric handle
(`src/exchange/fabric_memory.*`), rounded up to the allocation granularity. Without fabric
handles (no support, or no IMEX channel open), `auto` logs why and uses `cudaMalloc`; `require`
fails.

The hello also carries whether the receive ring is in fabric memory and the GPU's NVLink domain:
the cluster UUID and clique id from NVML's fabric info (`nvidia-smi -q`, section Fabric). A peer
whose GPU is in this GPU's domain, both rings in fabric memory, gets the path "NIXL over the
NVLink fabric" (`choose_path()` in `src/exchange/path_choice.*`), on this host or another; every
other peer gets the path described above (TCP lanes to another host). `require` fails at connect for a peer that cannot be reached that way.

UCX picks its transport per endpoint and says nothing when `cuda_ipc` cannot map a peer's memory.
So after connecting, a worker times up to 8 writes, as large as the transport's largest, to each
peer on the fabric path, into its own credit frames there, and logs the best rate: other workers
still connecting can stall a write. Below 150 GB/s it warns
(`require`: fails) that UCX did not take `cuda_ipc`. A write that takes over ten seconds is not
tried again, and one that is not done after two minutes fails the connect in every mode: its
bytes could still land in the peer's frames once the transport uses them. `UCX_PROTO_INFO=y`
prints the transport of each UCX protocol, for example `cuda_ipc/cuda` for a put from
`cuda/GPU0` to `cuda/dev[0]`.

The ring sizes are settings, the same on every worker: `sirius_exchange_frame_bytes` (8 MiB),
`sirius_exchange_send_frames` (16, shared by the peers) and `sirius_exchange_recv_frames_per_peer`
(8). A worker's ring memory is `frame × (send frames + receive frames × peers)`, outside the GPU
memory budget: 576 MiB with 8 workers by default. For NVLink between nodes, set 16 MiB frames, 32
send frames and 16 receive frames per peer, which keep two 128 MiB writes to a peer in flight,
and `SIRIUS_UCX_RAILS=1`: 2.25 GiB with 8 workers, 18.3 GiB with 72 (credits on demand, #2371,
would bound it). With that sizing one GPU pair moved 670 to 687 GB/s, and 606 with 8 receive
frames per peer; with `tcp` on bond0 for the notifications, 623 to 652 and 471 to 488. With the
default sizes it moved 312.

`scripts/distributed_test_nixl_pairs.sh <node1>,<node2>` runs the hidden `[nixl_pairs]` test on
two nodes of a Slurm partition, one worker per GPU paired with the same GPU on the other node: one
and four pairs, one and both directions, 1 GB and 128 MB batches, then smaller batches, then a
check of every value. It writes `summary.md` with GB/s per phase next to raw NIXL's.

### Operators (`src/op/sirius_physical_exchange_{sink,source}.*`)

`EXCHANGE_SINK` routes by an `exchange_spec`:

| Mode | Routes | Notes |
|---|---|---|
| `hash` | by a hash of the key columns | PARTITION's key casts; its own seed, so PARTITION's split of each worker's share stays even. With `null_keys_to_every_worker`, a row with a NULL in a key column goes to every worker |
| `range` | by the key columns against world − 1 boundaries | Input batches sorted on the keys; each worker's rows are one sorted run, cut at `lower_bound` as `SORT_PARTITION` cuts, or inside the rows equal to a boundary when it comes with an equal-key fraction |
| `broadcast` | every row to every worker | |
| `gather` | every row to one worker | With `ordered`, each batch travels under the position of the task output it came from |

Routing runs in the producer GPU task under its memory reservation. Hash and range already
produce owned pieces. Gather, broadcast and single-worker routing reuse a whole owned table or
copy a borrowed or sliced table once, even for self delivery. All broadcast destinations share
the result. A view keeps only the input reader backing its columns. The producing thread
finishes GPU reads and releases borrowed views before a retry can move to another thread.

**Reader ownership.** Preparation and forwarding require a dense list of batch handles.
Idle diagnostics may skip null slots and retain the original indices. Each prepared slot
owns a reader directly until a view or forwarded output shares it. A forwarding operation
may reorder or omit batches. Sharing one slot does not pin the others.

The task prepares its current input even when it resumes in the middle of a pipeline.
When sealing an output, borrow its own reader first, then a prepared input reader for the
same batch object. Row identity can survive replacement during deferred materialization
and does not identify a lock. Hold a fresh reader for any other batch through stream
completion, including the exception path.

Two failures before publication have different recovery points.

- **Materializing a borrowed output.** The producer has returned, but the owned checkpoint
  is incomplete. Projection (including mixed expressions), table scan and window can recompute
  from their task inputs. Scan and window claim the input before execution. Retrying the
  task reuses that input without advancing the repository or partition cursor. Extend this
  list only after verifying that replay cannot repeat a side effect. If a producer may have
  committed state, such as a LIMIT quota claim, the task fails instead of repeating it.
- **Routing an output.** The task resumes from the owned checkpoint. Only an immediately
  preceding reference-only projection that actually returned a borrowed table replays from
  its input. A MARK join build records its nonempty marker after sending to all destinations,
  so discarding an unpublished route cannot suppress the marker on retry.

The local attempt runtime accepts owned GPU tables only. Its `try_send_from` entry point
reserves FIFO capacity for the generation and one production slot before invoking the caller
inline. On `would_block`, retain the task input and retry with its capacity waiter. Production
runs under the pipeline reservation. Successful enqueue transfers the output to the inbox and
returns the production slot before synchronous delivery. Rejection holds the slot through
destruction of the unadopted output. Inbox byte charges last until downstream adoption or
physical retirement. The retirement permit lasts as long as the corresponding release work.

**B3 integration contract.** The current SQL sink still uses the static worker transport below.
The local API bounds one output per call. Connecting it to the scheduler requires admission
before GPU production and bounded pending output across destinations. Gather needs its target's
capacity. Broadcast shares one owned batch and records which destinations have accepted it.
Hash and range must bound the number and bytes of outstanding slices. Before publication a
production retry may rerun routing. Once any destination accepts a slice, retain the remaining
owners and their original positions with task-local delivery progress. A delivery retry sends
only uncommitted destinations and slices. It must never replay an accepted prefix.

Finalizing the sink ends the stream to every worker that may receive it. A batch with no rows is
neither routed nor sent, so a range exchange needs no boundaries when no worker has rows.

Behind a partial aggregate (`HASH_GROUP_BY`) the sink takes a PIPELINE barrier
(`input_barrier_for()`), so the partials are sent while the scans below still run. Behind the
default FULL barrier a worker would hold everything its partial aggregate makes before it sends
the first row. The barrier is PIPELINE and not PARTIAL because the spill order
(`make_spill_order`) ranks a PARTIAL input with its unfinished producer until the consumer has
created a task.

`EXCHANGE_SOURCE` starts a pipeline with what every expected sender sent:

- **Hint chaining.** Its child sink's pipeline wires a port into it that carries no data. While
  the source waits, its hint names that pipeline's head, so the task creator's walk reaches this
  worker's own scans.
- **Unordered,** each batch is a task on arrival.
- **Ordered,** nothing is released until every sender has ended. Then everything goes out as one
  task, by worker and then batch number. Worker i holds the i-th range of the sort order, so this
  is the global order once each worker's batches are numbered in that worker's order (below).
- **Waiting batches can spill.** Arrivals wait in the repository of that port, where the downgrade
  executor moves them to host or disk like any port's batches. An ordered gather keeps each batch
  there at partition = sender worker, position = batch number. A spill moves a batch in place, so
  both survive it, and the release reads them back from the repository in that order. The one
  task of an ordered gather brings every spilled batch back to the GPU at once.
- **Under `MERGE_AGGREGATE` or `MERGE_TOP_N`** the source ends its own pipeline, as a partial
  aggregate would, so the merge runs once over every worker's partials.
- **A stream that brings nothing** still hands on one empty batch, shaped like the stream's
  batches, as a local producer would: a hash join, for one, waits for a batch on each side. A worker
  that a gather does not target hands on none, since an aggregate there would make a row of
  nothing.
- A failed exchange is the exception of the source's next task.
- **A gate** (`hold_until()`) keeps arrivals until this worker has made something their consumer
  needs. The range exchange of a sort uses it: a worker that has its boundaries sends at once, and
  the receiving worker's `SORT_PARTITION` must not cut those rows before its own boundaries exist.
  The gate reads the sort's range layout (`ready()`), the flag `SORT_PARTITION` checks a batch
  against.
  Once the source binds its repository, batches arriving at a closed gate stay there without
  scheduling a task. Completing the local boundary task wakes the source to drain those batches.
  Exchange errors and the last sender's end still wake it immediately.

`exchange_service` is one process's end of every exchange. It holds what arrives for a stream
before the stream's source is planned, and replays it when the source attaches.

**Order through the final gather.** A worker's `MERGE_SORT` tasks finish in any order: its
partitions are merged concurrently. The order is in each output's position, the partition's index
(see [MERGE_SORT](operators.md#sirius_physical_merge_sort--merge_sort)), which the single-process
sink sorts by. The ordered gather keeps it the same way:

- `distribute_plan()` marks the sink of an ordered gather (`exchange_spec::ordered`).
- That sink sends each batch with its task output's position as the batch number
  (`transport::send(..., number)`), in place of the transport's count of sends. The number rides
  in the frame notifications that already name the batch, so the wire format is unchanged, and
  the end of stream still carries how many batches were sent.
- Only worker 0 buffers batches for reordering. Its source holds them by (worker, number) in its
  port's repository until every sender has ended. A remote sender still holds an outgoing batch
  while waiting for queue space and while the transport stages its frames.

A position names one batch: two batches at one position, a position sent twice, or a stream that
mixes batches with and without positions fails the query rather than guess an order. Output
without positions (no `MERGE_SORT` below the gather) is numbered in send order, as before.

### Collectives (`src/exchange/all_gather.*`)

An all-gather sends one small table from every worker to every worker. Its tables are queued
without waiting for room in the send queue (`max_queued_bytes`), where exchange sinks' smaller
batches can otherwise hold a join's filter back until the scan it is for has sent everything. It
has two forms:

- `pending_all_gather` sends this worker's table when it is made and keeps the others' as they
  arrive. It never waits. A callback tells the caller when every table is in, or when the
  exchange has failed, and the tables stay held until it is destroyed, so a retried task can
  take them again. A table that landed in host memory is copied back to the GPU each time they
  are taken. The copy is the caller's alone and is freed on the stream that copied it, so a
  caller that reads it on its own stream lets that stream drain before it lets the copy go, on a
  failure too. Given a time limit, it fails once a worker has missed it, and a worker that
  answers later does not make it good. The limit runs from when the gather is made, and a worker
  has met it once its table and its end marker have arrived here: sending them in time is not
  enough. No thread waits for that either: the transport's engine thread passes the time to
  every attached receiver about every 100 ms (`transport::options::on_tick`,
  `inbound::on_tick`), one receiver at a time with no list of them to allocate, so an idle tick
  cannot fail the transport for want of memory. A receiver that throws there fails its own query
  on every worker, as one that throws on a batch does, and the transport carries on. One that
  throws when it is told of a failure is passed over, whether or not the warning about it can be
  written, so the query's other receivers and the peers are still told.
- `all_gather()` is the same with a wait, for a caller that may block: it returns once every
  worker's table has arrived.

It is used four ways:

- **`SORT_SAMPLE` in distributed mode**, without waiting. Each worker shares up to 1024 evenly
  spaced rows of its sorted sample, and every worker merges them all in worker order. From the same
  global sample each worker derives the same world − 1 range boundaries for the exchange after it,
  and its own `SORT_PARTITION` boundaries from inside its range. A worker's say is scaled by how
  much of `sort_sample_bytes` its sample reached, so a range-exchanged sort left at the default
  (0, all input) takes one scan batch instead; a sort that stays on worker 0 has no exchange and
  still waits for all its input.

  A key with many rows is cut across the workers and across each worker's `SORT_PARTITION`
  ranges, as a sort in one process cuts it across its ranges. Every boundary comes with the
  fraction of the rows equal to it that precede it in the global sample. The exchange sink sends
  that fraction of a batch's rows equal to an exchange boundary to the lower worker
  (`set_exchange_boundaries()`), so each worker's range of the global sample is its equal share of
  it, and may start or end inside the rows of one key, or inside one sample row. Every cut is
  placed within its key's run in the sample. The exchange puts boundary i at i / workers
  of the sample. Several exchange boundaries can fall within one key, and the receiver
  counts only the fraction of that key routed to it. For a finely sampled exchange, a
  boundary on a singleton key can snap to the beginning of that key's run.
  An equal share of the sample is an equal share of the rows when the workers read about the same
  amount. A summary is not sized by what its worker read: it has 1024 rows once the worker's
  sample reached `sort_sample_bytes`, or 32 for each range the worker asked for if that is more.
  So a sample row of a worker that read more stands for more of the input.
  Rows equal on every sort key can go to either side of a boundary, so the result is still
  sorted. The split follows `SORT_SAMPLE`'s switch, which the `ORDER BY` planner turns on.

  For a sort that splits equal keys, each sender includes the bytes and rows its input
  represents in the sample stream's end marker. Each receiver sizes merge partitions for
  its expected share of those totals using its own byte target, even when its scan was empty.
  It also keeps at least the partition count for its own input because disjoint key
  ranges can send all of that input back to it. Query-wide planner estimates, including scan
  projections derived from planner cardinality, count once across workers. The planner
  estimates of the workers still reading need not agree, since a scan projection carries the
  ratio each worker measured below the sort. What the estimates expect together is their
  mean. The rows of it beyond those the workers counted are shared among the workers still
  reading in proportion to their own estimates, and each share is taken at that worker's own
  row width. So one sender with wide rows does not size every receiver, and a sender with
  narrow rows, which has read more of them when a sample is cut off by bytes, does not hide
  it. Where a worker's own estimate is above that mean, the difference counts as that
  worker's own rows too: a worker that holds most of the rows looks the same as one whose
  filter passes more of them, and the exchange can send it all of its rows back. An equal
  share is taken of that mean, or of the plan's own rows if those are more: every worker
  knows them from its plan (`request::plan_rows`), and a projection can be low on every
  worker but one. The plan's rows do not change what a worker's own estimate adds to its
  own input.

  A receiver sizes and places its merge cuts using the sender summaries whenever the cluster
  could exceed the row limit or its byte target. Within its key interval, it finds each
  key's occurrences on every sender. Each occurrence represents an equal share of that
  sender's rows and bytes. The receiver pools the contributions for equal keys and counts
  the fraction it receives at each end of the interval.

  A sender with a local runtime projection reports its observed row count separately.
  The receiver subtracts the rows already read from the largest cluster estimate. Each
  unfinished sender gets twice its equal share of the remaining rows, capped at the remaining
  total (`uncounted_rows_share()`). For each key, the receiver adds the contributions from all
  unfinished senders before dividing the weight among the key's occurrences. With eight
  equally sized inputs and samples, a key sampled 64 times on each sender gets the same
  weight as 512 distinct sample rows together.

  The two-share margin avoids sizing every worker for the whole sort. The row budget per
  partition is half of cuDF's row limit. A receiver that gets more than four shares can
  still exceed that limit and fail in the merge.

  For bytes, the receiver carries each sender's contribution to the plan-adjusted total into the
  key interval receiving its data. A higher sender-specific projection also counts. It expresses
  both amounts in partitions at the applicable limit and cuts at equal intervals of that
  accumulated weight. Thus a dense set of keys can receive several cuts even if it occupies
  only a small fraction of the sample. The row and byte constraints can dominate at different
  keys. The cuts first account for each sender's measured or locally projected rows and
  bytes. The planner can add up to `max_estimated_sort_ranges` partitions for load those
  cuts do not cover. Estimated rows get that allowance first, even if measured bytes
  already filled the receiver's sample-based byte cap. Estimated bytes can use the rest
  up to the byte cap. Beyond the rows, a worker keeps at most one
  partition for each row of its part of the global sample, as a sort without the split
  does, and two when its part is shorter than that
  (`size_own_sort_ranges()`). A sampled key can therefore be the key of several boundaries,
  which differ in their fractions. Such a key is held once: the boundaries name its row
  (`sort_boundaries::rows`), and SORT_PARTITION searches each batch for the distinct keys
  only.

  Every distributed `ORDER BY` splits equal keys (`wrap_order_by()`). Framed windows normally
  split on the full key, but can also keep equal keys together by cutting on the partition
  keys alone. In either mode, `distribute_plan()` rejects `WINDOW` before visiting its sort.
  Only sorts that split equal keys reach the distributed boundary hook.

  The boundary work is two tasks, and neither takes a batch:

  ```mermaid
  flowchart LR
      T1["task 1<br/>merge key rows,<br/>send this worker's summary"] --> W(["no task, no thread:<br/>the pipeline stays open"])
      W -->|"last worker's summary arrives:<br/>the transport schedules the pipeline"| T2["task 2<br/>merge every summary,<br/>make the boundaries"]
      T2 --> P["batches pass through<br/>to the range exchange"]
  ```

  A worker with no input still runs both, since the others wait for its part. The sorted batches
  stay in the operator's port, where they can be spilled, until the boundaries are made.
  `distribute_plan()` sets a `sample_all_gather_boundaries` on the plan's `SORT_SAMPLE`
  (`set_cross_worker_boundaries()`), which the operator asks instead of cutting its own sample:
  `share()` in task 1, `ready()` when the task creator asks for a task, `make()` in task 2.
  The range exchange's boundaries and their fractions go into the sample's range layout
  (`set_exchange_boundaries()`), which `distribute_plan()` hands to the range `EXCHANGE_SINK`
  (`set_range_layout()`) to route by.
  `share()` synchronizes its CUDA stream before it returns, since task 2 reads the worker's own
  summary on another stream. It cannot be set again once the first task is claimed. A query that
  fails on any worker fails the gather on every worker. So does the time limit: each worker has
  10 minutes (`default_timeout`), counted from when its own task 1 makes the gather, to receive
  every worker's summary and end marker. A summary that a peer sent in time but that was
  delivered late misses it, so a timeout points at a peer's sampling task or at delivery. The
  limit is there because a worker that died says nothing, and the transport's stall timeout
  counts only while it has work in flight. It keeps what it gathered for a retry of task 2, and
  frees it once the boundaries are made. If task 2 fails, it waits for its stream before it lets
  go of a summary it copied from host memory.
- **The description check** (below), with a wait, on the client thread.
- **The Bloom merge** (below), with a wait.
- **The complete-group HAVING proof** (`complete_group_pass` in `distributed_plan.cpp`), with a
  wait, while the plan is built: every worker joins one all-gather for each HAVING above a merge,
  with or without a key of its own, and sends the key it chose and its files' key ranges. Each
  worker opens no footer when its share of a scan has more than 1,024 remote or 16,384 local
  files (`complete_group_footer_limits`, engine-owned). Every attempted open counts, since a
  cache entry is not a verified hit for the current file. On missing or invalid bounds or an
  overlap within its shard, the worker stops scheduling reads and reports no proof in the same
  all-gather. Split files count once in the
  global range check; repeated occurrences of a file still count separately. See
  `enable_complete_group_having` in [Configuration](configuration.md).

`leave_all_gather()` takes part in an all-gather with nothing and returns at once, dropping what
the others send. A worker that would ignore the gathered tables uses it, so it never waits on a peer
that may be waiting on it.

## The plan rewrite

`distribute_plan()` (`src/planner/distributed_plan.cpp`) runs after
`insert_gpu_pipeline_operators()`. It walks the wrapped plan, tracks whether each subtree's rows
are spread across workers, range-partitioned, or on worker 0, and puts an exchange where the
single-process plan already partitions:

| Plan shape | Exchange |
|---|---|
| `HASH_JOIN`, each side `CONCAT → PARTITION → input` | `hash` on that `PARTITION`'s join keys and casts, below it |
| the same, with a small build side | `broadcast` of the build side; the probe side stays where it is |
| `NESTED_LOOP_JOIN`, each side `CONCAT → PARTITION → input` | `broadcast` of the build side; the probe side stays where it is |
| `DENSE_COUNT_JOIN`, each side `PARTITION → input` | `hash` on the join key, both sides |
| `MERGE_GROUP_BY → PARTITION → HASH_GROUP_BY` | `hash` on the group keys, between `PARTITION` and `HASH_GROUP_BY` |
| the same, with `COUNT(DISTINCT)` | `hash` on the group keys, below `HASH_GROUP_BY`: partial distinct sets are LIST columns, which the wire does not carry |
| `MERGE_AGGREGATE → UNGROUPED_AGGREGATE` | `gather` to worker 0, between them |
| `MERGE_TOP_N → TOP_N` | `gather` to worker 0, between them; a row outside its worker's top N is outside the overall top N |
| `MERGE_SORT → SORT_PARTITION → SORT_SAMPLE → SORT_KEY_SAMPLE → ORDER_BY` | `range` between `SORT_PARTITION` and a distributed `SORT_SAMPLE` |
| the result | `gather` to worker 0; after a distributed sort, ordered by worker and by `MERGE_SORT`'s positions within a worker |

`GPU_SCAN`, `FILTER`, `PROJECTION` and `DYNAMIC_FILTER` keep their input's placement, and so does
the `DISCARD_SINK` of a `COPY ... (FORMAT sirius_discard)`: each worker drops and counts the rows
it holds, and the `MERGE_AGGREGATE → UNGROUPED_AGGREGATE` above it gathers the counts. A `CTE`
places nothing itself: each worker materializes its share, and the `CTE_SCAN`s under the consumer side
take the materialization's placement. A hash exchange may start from an input on worker 0 alone (a
gathered scalar): worker 0 sends its rows by key, and the other workers' copies of it hold none.
A `GPU_VALUES` (a `VALUES` list, or a `count(*)` DuckDB answered from Parquet metadata) is on
worker 0 the same way: every worker planned the same rows, so the other workers' copies emit none.

A hash join's build side is broadcast when its estimated size is at most 1 GiB and at most the
probe side's divided by workers − 1, and when its join type emits build rows only with a probe match.
A hashed `MARK` join (`IN`, `NOT IN`, `ANY`) sends build rows with a NULL key to every worker: one
NULL build key makes an unmatched probe row's mark NULL rather than false, on whichever worker that
row is. Each worker also sends one row of its build input to every worker, so a worker's share is empty
only when the whole build is: a NULL probe key's mark is NULL against any non-empty build. That
row matches nothing off its home worker, since every probe row with its key hashes there.
A `RIGHT_SEMI` or `RIGHT_ANTI` join builds on its kept side, and streams its probe side instead of
collecting it, when one worker's share of the kept side fits that worker's
`max_build_probe_resident_bytes` budget: the planner divides the estimated size of the whole kept
side by the worker count. Equal join keys go to the same worker, so a worker can receive much
more than this average. Before partitioning, each worker checks the decoded bytes and row
count it actually received. If the bytes reach the budget, the rows exceed the cuDF table
limit, or either measurement is unavailable, that worker waits for the probe and sizes its
partitions from it. It then folds the probe and processes the kept side in batches. Other
workers can still stream their probes.
For a single Parquet scan with a constant range on an integer or `DATE` column, Sirius multiplies
the unfiltered row count by the fraction of the column's min-to-max range that the filter keeps.
It uses this estimate only when it is lower than DuckDB's estimate for the filtered scan.
Sirius prefers the footer row count when available. With supplied `column_statistics`, Sirius
skips the footer pass for multiple files but can still read a single file's footer for its row
count. If no footer count is available, Sirius uses DuckDB's unfiltered row estimate with the
supplied bounds. For a single file, Sirius retains the footer endpoints alongside the row
count so that a copied plan can still estimate the range after it loses the open reader.
This calculation assumes values are spread evenly from min to max, so a single outlier can
widen the span and make the estimate too low. An integer column wider than 64 bits and a
`DATE` column whose min or max is `infinity` keep DuckDB's estimate.
A nested-loop join refuses the types that emit unmatched build rows (`RIGHT`, `OUTER`,
`RIGHT_SEMI`, `RIGHT_ANTI`), since every worker holds the whole build.

Refused with `not_implemented_exception`: `COUNT(DISTINCT)` with grouping sets, `ORDER BY` on an expression, a DuckDB table (#2374), a
`read_parquet` of one remote URI (#2377), `filename` or `file_index` of a split table, byte
ranges carried by the plan itself, a nested column crossing an exchange (grouped `STDDEV_SAMP`
and ungrouped `COUNT(DISTINCT)` partials), and any other operator. Only Parquet tables read through
`read_parquet`'s file list are split across workers.
Running such an operator on each worker's share would return a wrong answer.

- **Scan shards.** A split is a file or a byte range of a file, and a worker's shard is the
  splits it reads. When a scan is lowered, one builder (`build_shards`) makes the scan's record:
  its files, the size of each local file, and every worker's shard. A table's local parquet files
  are laid end to end and cut into equal byte spans, one per worker (`byte_ranges_for_worker`).
  A worker reads the row groups whose start offset falls in its span
  ([`parquet_byte_range`](../../src/op/scan/parquet_byte_range.hpp)), so every row group is read
  once, and a one-file table still splits. A table of one row group lands on one worker. Remote
  files take no byte ranges: file `i` goes to worker `i mod world`. The record is part of the
  plan description, so a worker that follows a description reads the shard that the description
  gives it. Every worker binds every file, so DuckDB plans every worker from the same statistics.
- **Same files on every worker.** For now every worker reads the same folder path and is assumed
  to have the same content there, as copies or on a shared file system. If a worker sees other
  files (another path, count, order or size), the query returns an error. It never runs on one
  worker's list alone and never returns a wrong answer. The workers compare their lists when
  they plan (next item). When a worker then opens a file of its share, the file must still have
  the size its byte range was cut from, and every row group must start inside the file.
  Two things are outside this rule. Remote files (a path with `://`) are compared by path
  only: their listing may give no size, and they are dealt whole. Statements that Sirius leaves
  to DuckDB are not checked: see [Limits](distributed-gateway.md#limits).
- **Stream ids** come from the connection's distributed-query count, the same on every worker
  because every worker runs the same statements.
- **Description check.** Before running, every worker all-gathers a hash of the bytes of the
  plan description that it built: the operator tree's fingerprint, the exchanges, the join
  decisions, the sort sample sizes, and each scan's record. The payload is one `INT64` column
  with two non-null rows (the hash and the complete-group HAVING flag). An incompatible payload,
  including the older hash-only payload, fails the query even when the optimization is off.
  Every worker fails the query if any hash differs, and none runs before every worker has built
  its plan. A worker given a description by `sirius_worker_use_plan` builds and hashes it. First it
  compares its scans with the description's, one by one in the order they are lowered: the record
  it made of a scan (the files, their sizes, the shards) must be the description's. It stops on
  a difference (see [Shared plan](distributed-gateway.md#shared-plan)).

### Adding a distributed behaviour

A distributed plan holds the single-process operators and the two exchange operators, and nothing
else. Where an operator needs the other workers in the middle of its work, it asks an interface:

| Operator | Interface (no `exchange/` include) | Across workers (`src/op/distributed/`) |
|---|---|---|
| `SORT_SAMPLE` | `cross_worker_sort_boundaries` | `sample_all_gather_boundaries` |
| `HASH_JOIN`'s filter publisher | `cross_worker_filter_merge` | `bloom_all_gather_merge` |

- The interface sits beside its operator and speaks of samples, filters and processes, not workers
  or streams. With none set, the operator runs as in one process.
- The implementation holds the `exchange_service` and its stream ids.
- Only `distribute_plan()` builds one and sets it, through one call per hook
  (`install_sort_boundaries()`, `install_filter_merge()`), and it records the decision in
  `plan_description` (and in `encode`/`decode`), which is what the workers compare.
- One hook on every operator covers the rest: `add_finalize_listener()` (act when an operator's
  pipeline ends). A task owed with no input is one whose input is an
  `input_free_operator_data`.
- An implementation must not hold a GPU worker thread while it waits for another worker. It gives
  its part in one task, lets the task end, and has the operator's pipeline scheduled again when
  the other workers' parts are in, as `sample_all_gather_boundaries` does.

A new behaviour adds an implementation, an interface if its operator has none that fits, and a
case in `distribute_plan()`: not an operator class.

## Dynamic filters across workers

After a join's exchange, a worker's build holds only its share of the keys, so a filter from it
alone would drop rows another worker's build matches. In distributed mode a publishing join
carries a `cross_worker_filter_merge` (`bloom_all_gather_merge` in `src/op/distributed/`) and a
publication policy every worker shares (`merged_bloom_policy`). Every worker then:

1. builds a Bloom of one size for each key, from the plan's build estimate clamped to
   [2^16, 2^30] keys and to the Bloom budget (4x `scan_task_batch_size`) over the copies a worker
   holds, one more than the workers for each key. A budget under the Blooms at 2^16 keys plans
   no merge, and the join publishes nothing;
2. all-gathers it with a header (key rep, family, scale, size);
3. ORs the others into its own, and publishes it.

A key whose filters cannot all be merged publishes nothing: a worker sent none, a header differs,
or a worker missed the 2-minute wait. IN-lists and zone maps are not published in distributed mode.

A build split into several partitions accumulates its Bloom from every batch instead, and merges
it the same way, at the same size, so a worker on either path merges with the others.
`max_dynamic_filter_bloom_bytes_per_gpu` does not cut a distributed Bloom: the merged filter holds
every worker's keys, and one cut far below them passes almost every probe row. Right semi and anti joins plan no
BUILD_FILTER stage in distributed mode (`distribute_plan()` removes it), so they publish nothing.

A worker with an empty build still merges, contributing an empty Bloom. A worker
that never saw a whole build joins each key's all-gather without a filter, so the others drop
that key at once instead of waiting out the timeout. It does so as soon as its build side ends
(a finalize listener on the build `CONCAT` closes the join's publication), before its probe side runs, and without
waiting (`leave_all_gather`): a worker holding build rows holds its probe side until the merge
completes, and that probe side may be what the other worker's probe waits on.

These rules are the publication policy that `merged_bloom_policy()` gives a merged join:
`bloom_only` (no IN-lists), `fixed_bloom_keys` (every worker's Bloom has the same size, uncapped) and
`publish_when_empty_or_drained` (an empty build or drained targets still take part). With one
worker, all three keep their defaults and the publisher behaves as on one GPU.

A join whose build is broadcast publishes from its whole build, as on one GPU, with nothing to
merge. A join that hashes both sides and whose estimated build is under 2^14 rows publishes no
filters.
Filters stay optional and the join authoritative, so a missing filter costs speed, never
correctness.

## Settings and build

The settings are in [Distributed Execution](configuration.md#distributed-execution). The exchange
belongs to the process: with `sirius_exchange_peers` already set, `SET sirius_exchange_worker`
connects it and waits for every peer; set the other way round, the first distributed query
connects it. Once it is connected, none of the settings can change, on any connection. Set
`enable_duckdb_fallback = false` on every worker: one worker falling back to the CPU alone would
return a wrong answer.

Every Sirius build includes the NIXL fabric (NIXL with its UCX backend, built with Sirius), so a
distributed query needs no extra build option or runtime path. A released extension is the
exception: it leaves out the settings and functions of distributed execution. One command builds
Sirius and the [gateway](distributed-gateway.md):

```bash
pixi run build-distributed
```

`scripts/launcher_env.sh` holds the defaults every launcher sources. A value you export first wins.

| Variable | Default | Why |
|---|---|---|
| `UCX_TLS`, `UCX_NET_DEVICES` | `cuda_copy,cuda_ipc,tcp,self` on the interface of the worker's address | The transports tested on one host and on two. Left to itself, UCX also picks the host's InfiniBand ports, and on multi-rail GB200 hosts the workers then fail to connect ("Endpoint timeout"). `SIRIUS_UCX_RAILS=1` takes every UCX transport on the GPU rail NICs (`sirius_rail_devices` in `scripts/sirius_net.sh`: active RDMA ports in no bond, at the highest link speed). They carry UCX's notifications over RC, which the exchange over NVLink needs at full speed: 4 GPU pairs both ways moved 5.8 TB/s, against 4.9 to 5.2 with tcp on bond0 |
| `DUCKDB_AGENT_MODE` | 0 | DuckDB changes its output when an AI coding tool runs it; the workers and the scripts parse that output |

## Running TPC-H Q12 on 4 GPUs

`scripts/distributed_run_sql.sh <workers> <file.sql> [base port] [log dir]` runs a SQL file on N
local GPUs, worker i on GPU i, and prints worker 0's output. It prepends loading the extension,
`enable_duckdb_fallback = false` and the two exchange settings. It runs on one host only and
refuses more workers than the host has GPUs.

```bash
cat > /tmp/q12.sql <<'SQL'
create view lineitem as select * from read_parquet('/opt/sirius-ci/datasets/tpch_sf1000/lineitem/*.parquet');
create view orders as select * from read_parquet('/opt/sirius-ci/datasets/tpch_sf1000/orders/*.parquet');
.timer on
select l_shipmode,
  sum(case when o_orderpriority = '1-URGENT' or o_orderpriority = '2-HIGH' then 1 else 0 end) as high_line_count,
  sum(case when o_orderpriority <> '1-URGENT' and o_orderpriority <> '2-HIGH' then 1 else 0 end) as low_line_count
from orders, lineitem
where o_orderkey = l_orderkey and l_shipmode in ('MAIL', 'SHIP')
  and l_commitdate < l_receiptdate and l_shipdate < l_commitdate
  and l_receiptdate >= date '1994-01-01' and l_receiptdate < date '1995-01-01'
group by l_shipmode order by l_shipmode;
SQL
pixi run scripts/distributed_run_sql.sh 4 /tmp/q12.sql
```

Expected at SF1000: `MAIL 6233248 9344850` and `SHIP 6235412 9349394`, DuckDB's answer.

| 4 × GB200, Q12 SF1000 | First run | Warm run |
|---|---|---|
| Without the merged Bloom | 10.2 s | 6.55 s |
| With it (keeps 2.0% of `orders` before its exchange) | 10.0 s | 6.38 s |
| One GB200, one process | | 6.4 s |

The first run includes connecting NIXL to every peer. Q12 here is bound by the `lineitem` scan,
which every worker reads from the same shared storage, so 4 GPUs are no faster than one.

## Limits

- **Joins:** a nested-loop join that emits unmatched build rows is refused rather than run per
  worker.
- **Remote files:** an S3 table needs at least as many files as there are workers; local files
  split by byte range have no such limit (#2377).
- **Query start:** every worker must run the same statements in the same order, which is what
  numbers the exchanges' streams. So one connection per process runs distributed queries; another
  connection's distributed query is refused until that one closes. With `max_concurrent_queries`
  above 1, other connections can run local queries alongside it (#2378).
- **Unspillable buffers:** an `EXCHANGE_SOURCE` keeps arrivals in its port's repository, where
  they spill like any port's batches. It binds that repository when the query sets its pipeline,
  before any task is asked of it, and moves there what arrived earlier. Until then those
  arrivals, and batches held for a stream not yet attached, stay outside any repository and
  cannot spill. Exchange sinks' sends block once a worker's queued sends exceed 1 GiB
  (`transport::options::max_queued_bytes`; #2376); an all-gather's tables are queued over it.
- **Spill order of an ordered gather:** the source's port is a PIPELINE barrier, which the spill
  order (`pipeline::make_spill_order`) ranks as an input in use. So the downgrade executor
  reaches an ordered gather's waiting batches after the repositories whose consumers still wait
  for a producer, although nothing takes those batches until every sender has ended.
  [Issue #3106](https://github.com/sirius-db/sirius/issues/3106) tracks this spill order.
- **Blocking collectives:** a Bloom merge blocks a GPU worker thread until every worker's
  contribution arrives (#2375). `SORT_SAMPLE` no longer does.
- **Failures:** a query that fails on one worker (an error, an exhausted retry) is aborted on every
  worker: the worker tells its peers (`exchange_service::abort`), and each fails that query's sources
  and all-gathers at once instead of waiting; the next query runs normally. If opening fails after the window is tied to its distributed query, the opening guard
  aborts that query on its peers and retires it on the local worker (`distributed_session::fail_window_begin`), and so is one whose `distribute_plan()`
  throws after the query was numbered, or whose statement is found interrupted once its plan is
  made. A statement that fails while it holds a gateway's number (see
  [Cancel](distributed-gateway.md#the-coordinator)) fails that query on every worker too, also before
  the query is numbered here: a peer would wait for this worker in the description check.
  Without a gateway's number, a failure before the query
  is numbered tells no peer.
  A statement that fails after it was planned and before its window is tied to its query is
  not aborted either, and its peers wait out their timeouts: one cancelled
  or refused while it waits for admission, or a prepared statement whose window fails to begin.
  A lost peer or a failed transport is fail-stop: every later distributed query fails, saying
  the transport failed earlier, and nothing reconnects. To recover, restart every worker: a
  restarted worker alone cannot reconnect to peers whose transport failed, and its
  `SET sirius_exchange_worker` fails after the 2-minute connect timeout (#2373). The
  [gateway](distributed-gateway.md) does this restart.
- **Hosts:** two hosts, one GPU each, ran TPC-H Q12 at SF100 through the gateway, with UCX on
  TCP (`UCX_TLS` with `tcp`, `UCX_NET_DEVICES` set to the hosts' shared interface). The launch
  scripts set both by default (`launcher_env.sh`, [quick start](distributed-quickstart.md)):
  `tcp` on the interface of the worker's address, or with `SIRIUS_UCX_RAILS=1` the GPU rail NICs
  with every UCX transport.
  Between nodes of one NVLink domain the data goes over the
  [NVLink fabric](#nvlink-between-nodes-mnnvl), which two and four GB200 nodes with 4 GPUs each
  ran for all of TPC-H at SF30000, and between other hosts over TCP lanes (#2372).
- **Credits:** each peer gets a fixed share of the receive ring (8 frames of 8 MiB by
  default: `sirius_exchange_recv_frames_per_peer`, `sirius_exchange_frame_bytes`).
  Clusters much larger than 8 workers would need credits granted on demand (#2371).
- **Ring memory:** by default the rings take (16 + 8 x (workers - 1)) x 8 MiB per GPU (192 MiB
  at 2 workers, 576 MiB at 8; 2.25 GiB at 8 with the sizing for NVLink between nodes), allocated
  outside the GPU memory space's budget, which does not
  shrink for them. A worker on the TCP lanes path also pins, in host memory, a mirror the size of
  its receive ring and two send slots of one frame per lane. Reserving them from the space instead stalls any task whose request is clamped to the
  space's whole budget, so charging them waits for the budget to shrink with them (#2371).
- **CI:** the one-worker-per-process tests (`[nixl_multiprocess]`) need several GPUs and run only on
  developer machines (#2480).

## Tests

`pixi run build-distributed-tests` builds what `pixi run build-distributed` builds and
`sirius_distributed_unittest`: the test files with a case tagged `[topology_config]`, `[config]`,
`[exchange]` or `[planner]`, about 60 objects. `pixi run test-distributed` runs those tags, the
[gateway's SQL tests](distributed-gateway.md#tests) and the script tests. The other tags below are
in `sirius_unittest` only, which `pixi run make` builds. `pixi run test-distributed-sql` runs SQL
files on two GPU workers and compares each answer with DuckDB's: it needs no test binary.

| Tag | Covers |
|---|---|
| `[exchange][wire]`, `[exchange][batch_io]` | Headers and refusals; batches through 64 KiB to 1 MiB frames to the GPU and host |
| `[exchange][transport]` | All-to-all on 3 and 4 workers over the loopback fabric; one credit per peer; writes of several frames; shuffled notifications; batch numbers given by the sender; no room; failed writes |
| `[exchange][operators]` | Hash, range, broadcast, gather, ordered gather (by position when tasks finish out of order; spilled while it waits, against DuckDB's order), early arrivals, hints, failure; NULL keys to every worker; `VALUES` on worker 0 |
| `[exchange][byte_range]` | Byte spans tile every file exactly once across workers; one file split in two; balance by bytes |
| `[exchange][collectives]` | All-gather with and without a wait; distributed `SORT_SAMPLE` on skewed and empty inputs and on a key with many rows, and with a worker that has not shared yet; `SORT_SAMPLE` feeding a range exchange |
| `[exchange][planner]` | The plan rewrite: where exchanges go, refusals, the description check, a worker whose planning fails |
| `[exchange][distributed_session]` | The session: query numbering, windows tied to queries, connecting, a window that fails to begin |
| `[planner][one_worker_parity]` | One configured peer plans and runs like none |
| `[pipeline][finalize_listener]` | The callbacks run when an operator's pipeline ends |
| `[exchange][nixl]` | Two workers in one process over NIXL |
| `[nixl_multiprocess]` (hidden) | One worker per process and GPU: `pixi run scripts/distributed_test_nixl.sh 4` |
| `[exchange][path]` | The path rule (NVLink domain, fabric rings, staging, `require`); a frame ring in fabric memory |
| `[nixl_bandwidth]` (hidden) | All-to-all bandwidth, one worker per process: `TEST='[nixl_bandwidth]' scripts/distributed_test_nixl.sh 4` |
| `[nixl_pairs]` (hidden) | GPU pairs on two nodes, 1 GB to 64 KB batches, both directions, every value checked: `scripts/distributed_test_nixl_pairs.sh <node1>,<node2>` |
| `[dynamic_filter][probe]` | Merging two Blooms of one capacity |

## Files

| File | Role |
|---|---|
| `src/exchange/wire.*`, `batch_io.*` | Batch layout on the wire; sending and landing a batch |
| `src/exchange/transport.*`, `messages.*` | Credits, landing, end of stream, failure |
| `src/exchange/fabric.*`, `nixl_fabric.*` | Rings; the NIXL fabric and its start-up |
| `src/exchange/exchange_service.*`, `exchange_runtime.*`, `all_gather.*` | A process's exchange; collectives |
| `src/exchange/distributed_session.*` | A process's distributed state: its exchange, query numbering, each window's query, the statement that holds a gateway's number, abort and retire. `SiriusContext` creates it at the first distributed use, or at the first statement under a gateway's number; a process with neither has none |
| `src/op/sirius_physical_exchange_{sink,source}.*` | The operators |
| `src/op/cross_worker_sort_boundaries.hpp`, `src/op/distributed/sample_all_gather_boundaries.*` | `SORT_SAMPLE`'s boundary interface; boundaries from every worker's sample |
| `src/planner/distributed_plan.*` | The plan rewrite and description check; each worker's share of a table's files, and the scans no worker can split |
| `src/op/dynamic_filter/cross_worker_filter_merge.hpp`, `src/op/distributed/bloom_all_gather_merge.*` | The publisher's merge interface; the Bloom merge across workers |
| `scripts/distributed_run_sql.sh`, `distributed_test_nixl.sh` | Launchers on one host |
| `scripts/launcher_env.sh` | Defaults every launcher sources: `UCX_TLS`, `DUCKDB_AGENT_MODE` |
