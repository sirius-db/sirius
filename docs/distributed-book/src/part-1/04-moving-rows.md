# Moving rows between workers

Worker 2 holds a batch of `lineitem` rows whose keys hash to worker 5, which runs on another node.
The batch must get from one GPU's memory into the other's, and a slow receiver must be able to slow
its senders. The exchange does this in layers. Each is tested without the ones above it.

| Layer | What it does | Code |
|----|----|----|
| **Wire format** | A batch travels as one byte stream cut into frames, in the layout the host memory tier already uses. So the same frames can land on the GPU or in host memory. Columns are fixed-width or strings. | `src/exchange/wire.*`, `batch_io.*` |
| **Transport** | Send and receive rings, credits, landing, end of stream, failure. One engine thread owns it. | `src/exchange/transport.*`, `messages.*`, `fabric.hpp` |
| **NIXL fabric** | Registers the rings with NIXL's UCX backend, fetches every peer's metadata, sends a hello. After that everything is a NIXL write or a notification. | `src/exchange/nixl_fabric.*` |
| **Operators** | `EXCHANGE_SINK` routes batches by mode; `EXCHANGE_SOURCE` starts a pipeline with what the senders sent. | `src/op/sirius_physical_exchange_{sink,source}.*` |
| **Collectives** | An all-gather: every worker sends one small table to every worker. The description check and the Bloom merge wait for all of them; sort samples do not wait. | `src/exchange/all_gather.*` |

## Flow control: credits

- The receive ring is split evenly among the peers at start. A sender writes only into the frames it
  holds, and gets each one back once the receiver has copied it out.
- An incoming batch lands on the GPU if memory is free now, otherwise in host memory. With no room
  in either, its frames stay in the ring and keep their credits. That stops the sender until room
  appears.
- The rings are the only memory NIXL registers. By default a worker's rings take
  `8 MiB × (16 + 8 × peers)`: 192 MiB with 2 workers, 576 MiB with 8, 1.06 GiB with 16. For NVLink
  between nodes the documents set 16 MiB frames, 32 send frames and 16 receive frames per peer: 2.25
  GiB with 8 workers, 4.25 GiB with 16. This memory is outside the GPU memory budget.

## Which path the bytes take

Each worker chooses a path to each peer at start, and logs it.

| The peer is | Path | Measured |
|----|----|----|
| On this host, GPUs with peer access | UCX `cuda_ipc`, zero-copy GPU to GPU. With more than two workers on a host whose GPUs have no NVLink, the mirror of the next row instead | 8 RTX PRO 6000 on one host: 6.3 GB/s per GPU direct, 24.2 through the mirrors |
| On this host, no peer access between the GPUs | Host staging: one copy into a pinned shared-memory mirror of the peer's receive ring (`/dev/shm`), then host to GPU | Without the mirror UCX stages over TCP at about 1 GB/s |
| On another node of the same NVLink domain (GB200 NVL) | NVLink. The rings are allocated with a fabric handle so that the other node can map them | Up to about 780 GB/s each way per GPU pair, against about 98 GB/s over the RDMA rails. One pair moved 312 GB/s with the default rings and 670 to 687 with the larger ones and `ucx.rails: true` |
| On another host, no NVLink | TCP lanes: extra NIXL agents, each with its own connection and thread | 8.9 GB/s per worker between two GB200 nodes of 4 workers with 4 lanes each, on one 200 Gb/s port; about 0.2 GB/s without lanes |

Where the hosts have RDMA NICs and no NVLink between them, `ucx.rails: true` puts UCX on those NICs
and sets `exchange.host_staging: never`: workers then write each other's GPU memory directly over
RDMA (64.8 GB/s per worker on the same two nodes, against 33.0 over lanes on those NICs).

> **Check the path in the engine log.** On a GB200 NVL system each worker's engine log ([where the
> logs are](../part-2/03-run-sql.md#where-things-are)) should show every peer as\
> `exchange: worker 0 (GPU ...) -> worker 5 (GPU ..., NVLink domain ...): NIXL over the NVLink fabric`\
> For two workers on different nodes, any other path means that pair uses the network. After
> connecting, a worker also times up to 8 large writes to each NVLink peer and warns if the best is
> below 150 GB/s: UCX then did not take `cuda_ipc`.

Source: [`distributed-sirius.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-sirius.md), "Layers"
