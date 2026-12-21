# Configure

Two nodes have eight GPUs, and the first statement must wait until all eight workers have
registered. That number, the network to listen on and the host memory of each worker are settings
in one file.

One file, `sirius.yaml`, configures every machine when `$HOME` is shared. The launch scripts read
its `sirius.distributed` section; the rest configures the engine on each worker. It is looked for at
`$SIRIUS_CONFIG_FILE` (a missing file there is an error), then `./sirius.yaml`, then
`~/.sirius/sirius.yaml`. Every key is optional. Each `sirius.distributed` key has an environment
variable that wins over the file.

```yaml
sirius:
  distributed:
    cluster: tpch               # the gateway's name
    gateway:
      port: 9494
      min_workers: 8            # the first statement waits for this many workers
      join_wait: 600            # for at most this many seconds
      networks: 10.87.140.0/24  # listen on this host's first address in these CIDRs
    node:
      gpus: all                 # all, a list such as [0, 1], or slurm
      cpus: auto                # each worker on its own CPUs, next to its GPU
      quack_port: 9500          # worker i: 9500 + i
      exchange_port: 27000      # worker i: 27000 + i
    exchange:                   # the gateway gives every worker these
      mnnvl: auto               # auto | require | off: NVLink between nodes
      tcp_lanes: 0              # 0: 16 shared by the workers of a host
      # For NVLink between nodes: larger rings, and rails: true under ucx
      # frame_bytes: 16777216
      # send_frames: 32
      # recv_frames_per_peer: 16
    # ucx:
    #   rails: true             # every UCX transport on the GPU rail NICs
```

| Key | Variable | Default | What |
|----|----|----|----|
| `cluster` | `SIRIUS_CLUSTER` | `default` | Names the gateway and its state folder. One gateway per name |
| `gateway.min_workers` | `SIRIUS_GATEWAY_MIN_WORKERS` | 1 | Workers the first statement waits for |
| `gateway.join_wait` | `SIRIUS_GATEWAY_JOIN_WAIT` | 600 | Seconds it waits for them |
| `gateway.statement_timeout` | `SIRIUS_GATEWAY_STATEMENT_TIMEOUT` | 3600 | Seconds before a statement is cancelled on every worker; 0 is none |
| `gateway.networks`, `node.networks` | `SIRIUS_GATEWAY_PRIORITY_NETWORKS`, `SIRIUS_NODE_NETWORKS` | the default route's address, or 127.0.0.1 when the gateway starts the workers itself; the gateway's subnet | Which address to listen on, as CIDRs |
| `node.gpus` | `SIRIUS_NODE_GPUS` | `all` | The GPUs that get a worker |
| `node.cpus` | `SIRIUS_NODE_CPUS` | `auto` | `auto` gives each worker its GPU's share of the cores next to that GPU. Workers that share CPUs while DuckDB binds its threads stalled for minutes; `all` shares them without binding and was slower |
| `exchange.mnnvl` | `SIRIUS_GATEWAY_EXCHANGE_MNNVL` | `auto` | `require` fails instead of silently using the network |
| `exchange.host_staging` | `SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING` | `auto`; `never` with `ucx.rails: true` | `auto`: NVLink where the fabric reaches, else TCP lanes to other hosts. `never`: direct writes, for RDMA between hosts |
| `exchange.frame_bytes`, `send_frames`, `recv_frames_per_peer` | `SIRIUS_GATEWAY_EXCHANGE_FRAME_BYTES`, `…_SEND_FRAMES`, `…_RECV_FRAMES_PER_PEER` | 8388608, 16, 8 | The ring sizes, the same on every worker |
| `ucx.tls`, `ucx.net_devices` | `UCX_TLS`, `UCX_NET_DEVICES` | `cuda_copy,cuda_ipc,tcp,self` on the interface of the worker's address | Keep the defaults unless workers cannot connect. Never list `bond0` together with the rail NICs |
| `ucx.rails` | `SIRIUS_UCX_RAILS` | `false` | `true` puts every UCX transport on the GPU rail NICs (the fastest active RDMA ports that are in no bond). The exchange over NVLink needs it for full speed |

An error in the section (an unknown key, a wrong type) stops the scripts before they apply any of
it. The quick start's
[Configure](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-quickstart.md#configure)
section has every key. Engine settings a newcomer meets first (the rest are in
[`configuration.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/configuration.md)):

| Engine key | What |
|----|----|
| `memory.host.capacity_bytes` | Host memory per worker for data moved off the GPU. By default each worker takes 0.9 of the RAM of its GPU's NUMA node, so several workers on one machine ask for more than it has and the kernel can kill them. Set about 0.6 × RAM / the machine's workers (200Gi in the quick start's GB200 config) |
| `memory.disk.downgrade_root_dirs` | The spill folder. Disk spilling is off until it is set. Create the folder first, on a disk with free space |
| `executor.scan_manager.backend` | Leave the default, `native` (io_uring). `kvikio` is rejected |
| `operator_params.scan_task_batch_size` | Also sets the Bloom filter budget (4 times it). Give every worker the same configuration: with a shared plan, a worker refuses merged Bloom filters that its own budget does not hold |

Source: [`distributed-quickstart.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-quickstart.md), "Configure"; [`configuration.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/configuration.md)
