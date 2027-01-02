#Configuration

This document covers Super Sirius configuration: the `sirius_config` class, operator parameters, thread pool settings, and DuckDB SET variables.

## `sirius_config`

**Files:** `src/sirius_config.hpp`, `src/config/` (the typed configuration the user writes)

The `sirius_config` class is the configuration the engine runs with: what the user configured,
resolved against this machine's hardware. It provides:

- Hardware topology (GPU count, NUMA layout)
- Memory space configurations (GPU, Host, Disk)
- Thread pool configs for all executor types
- Operator parameters (batch sizes, limits)
- Telemetry options

### From file to engine

Configuration passes through two representations:

1. **`sirius::config::user_config`** (`src/config/user_config.hpp`) — what the user writes: the
   `sirius:` document as one typed block per YAML block (`src/config/options/`). Each option is
   declared once, with its key, type, fallback, validator, mutually exclusive alternatives
   (`capacity_bytes` | `capacity_fraction`), whether it is required when its block is present, a
   short description that ends every error about it, and whether it is a production setting (any
   other is developer-only).
   `user_defined()` tells a value the user wrote from a fallback. `read_user_config()` reads YAML
   text; `write_user_config()` writes the user's values back (optionally with every fallback too,
   or only the production settings).
2. **`sirius::sirius_config`** — the runtime configuration.
   `sirius::create_sirius_config(user, topology, nic_probe)` builds it: memory spaces through
   cuCascade's configurator, then a hardware-derived default for every option the user left unset
   (thread and reactor counts, operator batch sizes from GPU memory, REST limits from kernel TLS
   and the egress NIC), then the checks that need those values.

`SiriusContext::initialize(const config::user_config&)` resolves the configuration once telemetry
is up. `parsed_sirius_config` (from a file, a YAML node, or a `user_config`) is the translated
but unresolved form the extension and the C API hold before hardware discovery.

### Config File Resolution

Sirius searches for a config file in this order:

1. **`SIRIUS_CONFIG_FILE`** environment variable — explicit path
2. **`./sirius.yaml`** — current working directory
3. **`~/.sirius/sirius.yaml`** — user's home directory

If no config file is found, Sirius uses built-in capacity budgets of 95% of GPU memory and 90% of each backing NUMA node's RAM for pinned host memory.
Initial host pools target 10% of that node's RAM, capped by the host budget and rounded down to whole pools.

### Effective configuration (`SIRIUS_WRITE_EFFECTIVE_CONFIG`)

When asked, Sirius writes the configuration it runs with when it starts. Set
`SIRIUS_WRITE_EFFECTIVE_CONFIG` to a path to write it there, or to `1`, `true`, `on` or `yes` to
write `~/.sirius/effective_config.yaml`; unset, empty, `0`, `false`, `off` or `no` writes nothing.
The TPC-H benchmark runner writes it into each benchmark directory as `resolved_config.yaml`. The
file is replaced on every start and is readable by the owner only. It holds every value the config
file named, and spells out every production setting (below) the file left out: its default, or what
was derived from this machine — thread and reactor counts, REST limits, operator batch sizes,
initial host pools. Derived values are this machine's, so the file may not suit another. The file is
a record and is not on the search path above; copy it to `~/.sirius/sirius.yaml` to make those
values your configuration.

Every other setting is developer-only. All settings are read in every build, but only a build with
**developer mode** on writes the developer-only ones the config file did not name: configure with
`-DSIRIUS_DEVELOPER_MODE=ON` (`pixi run cmake -DSIRIUS_DEVELOPER_MODE=ON build/release`, then
`pixi run make`; the setting stays in the CMake cache). Resolving the file again on the same
machine runs with the same values; developer-only settings it leaves out resolve as they did the
first time.

Production settings (a setting with two spellings, such as `usage_limit_fraction` and
`usage_limit_bytes`, is one setting):

| Block | Keys |
|---|---|
| `sirius.memory.gpu` | `usage_limit_fraction`, `reservation_limit_fraction`, `downgrade_trigger_fraction`, `downgrade_stop_fraction` |
| `sirius.memory.host` | `capacity_bytes`, `capacity_fraction`, `reservation_limit_fraction`, `downgrade_trigger_fraction`, `downgrade_stop_fraction`, `block_size`, `pool_size`, `initial_number_pools` |
| `sirius.memory.disk` | `disk_id`, `capacity_bytes`, `downgrade_root_dirs` |
| `sirius.executor.task_creator`, `.pipeline`, `.downgrade` | `num_threads` |
| `sirius.executor.scan_manager` | `num_threads`, `backend`, `rest_n_reactors`, `max_readahead_scans` |
| `sirius.executor.scan_manager.rest` | `pin_to_irq_cpus`, `max_connections`, `min_mtu`, `conn_max_age_s` |
| `sirius.executor.scan_manager.cache` | `mode`, `eviction`, `min_prefetching_budget_fraction`, `eviction_threshold_fraction` |
| `sirius.executor.scan_manager.memory_prefetcher` | `enable` |
| `sirius.operator_params` | `max_broadcast_join_size`, `max_sort_partition_bytes`, `hash_partition_bytes`, `concat_batch_bytes`, `cross_join_task_bytes`, `sort_sample_bytes`, `max_build_hash_table_bytes`, `scan_task_batch_size`, `max_build_probe_resident_bytes` |
| `sirius.compression` | `enable_spill_compression` |

### Concurrent query admission

`sirius.max_concurrent_queries` is a positive startup integer, default **1**, shared by
connections to one DatabaseInstance. It bounds initialization through retirement. Additional
queries wait in a cancellable FIFO queue. See [Concurrent queries](concurrent-queries.md) for
the maintenance, error and multi-GPU contracts.

### Distributed launch section (`sirius.distributed`)

Sirius accepts a `sirius.distributed` section and ignores it. The distributed launch scripts
(`pixi run sirius-gateway`, `sirius-node`, `sirius-client`) read it, through
`scripts/sirius_distributed_config.py`, from the same file Sirius loads: the gateway's name,
ports, networks, the GPUs per node, and UCX transports. Each key sets an environment variable;
one you export wins over the file. Any error in the section, such as an unknown key, stops the
scripts with nothing applied. See the
[distributed quick start](distributed-quickstart.md#configure) for every key.

```yaml
sirius:
  distributed:
    cluster: tpch
    gateway: { min_workers: 8, networks: 10.87.140.0/24 }
    node: { gpus: all }
```

### `SIRIUS_DISABLE`

Set `SIRIUS_DISABLE` to any value other than `0` (for example `SIRIUS_DISABLE=1`) to prevent Super Sirius from initializing: it reads no config file and claims no GPU or pinned host memory, but still registers its functions and settings. Useful for CPU-only benchmarks, since Super Sirius claims most GPU and pinned host memory on startup.

```bash
export SIRIUS_DISABLE=1
```

These related modes have different behavior:

| Mode | Query execution | NVTX/Quent behavior |
|------|-----------------|---------------------|
| `SIRIUS_DISABLE=1` | Ordinary SQL runs in DuckDB; Super Sirius is never attempted | Sirius does not create its Quent context or configure automatic NVTX injection |
| `SET gpu_execution = false` | Ordinary SQL runs in DuckDB for that connection | The process-wide Sirius runtime remains initialized and, when Quent is enabled, NVTX injection remains armed because the setting is reversible and other connections may use Sirius; DuckDB emits no NVTX events unless DuckDB or another loaded component explicitly calls NVTX |
| Automatic CPU fallback | Sirius first rejects the GPU plan or fails during GPU execution, then DuckDB executes the CPU plan | NVTX remains active so any Sirius/libcudf work before the fallback is retained; the DuckDB portion emits events only if the executing code calls NVTX |

Use `SIRIUS_DISABLE=1` for a pure DuckDB CPU baseline in a process that contains the Sirius extension. Use `SET gpu_execution = false` when the initialized Sirius runtime must remain available to turn back on later.

### Value formats

**Sizes.** A value that represents bytes is a number with an optional unit; a bare number is
bytes:

| Suffix | Base | Example | Bytes |
|--------|------|---------|-------|
| `K`, `KB` | 1000 | `500K` | 500,000 |
| `Ki`, `KiB` | 1024 | `500Ki` | 512,000 |
| `M`, `MB` | 1000² | `512M` | 512,000,000 |
| `Mi`, `MiB` | 1024² | `512Mi` | 536,870,912 |
| `G`, `GB` | 1000³ | `8G` | 8,000,000,000 |
| `Gi`, `GiB` | 1024³ | `8Gi` | 8,589,934,592 |
| `T`, `TB` | 1000⁴ | `1T` | 1,000,000,000,000 |
| `Ti`, `TiB` | 1024⁴ | `1Ti` | 1,099,511,627,776 |

Units are case-insensitive (`8GIB` is 8 GiB) and may follow a space (`1.5 GiB`). Fractional values
are supported (`1.5Gi`) when they come to a whole number of bytes: `0.1 KiB` is rejected rather
than rounded. Sizes reach 2^64 − 1; negative values are rejected. Follows the
[Kubernetes resource units](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/#meaning-of-memory)
convention.

**Durations.** A number with a unit — `ns`/`nsec`, `us`/`usec`, `ms`/`msec`, `s`/`sec`/`seconds`,
`m`/`min`/`minutes`, `h`/`hr`/`hours`, case-insensitive — or a bare number in the key's own unit
(`*_ms` keys count milliseconds, `*_s` keys seconds). Exact as well: `1.5s` for a key counted in
seconds is rejected rather than truncated. The REST `*_s` keys and the memory prefetcher's `*_ms`
keys accept units too (`request_timeout_s: 2 min`).

**Numbers.** Integers are decimal: a leading zero (`010`, which YAML 1.1 reads as octal) and hex
are rejected. Booleans accept `true`/`false`, `yes`/`no`, `on`/`off`, `y`/`n`. Enumerations take
the spellings listed with each key.

```yaml
sirius:
  memory:
    host:
      capacity_bytes: 64Gi       # 68,719,476,736 bytes
      block_size: 1Mi            # 1,048,576 bytes
  operator_params:
    scan_task_batch_size: 512Mi  # 536,870,912 bytes
```

### Errors

A configuration that cannot be used is rejected with the key it concerns, by its full path:
`'sirius.executor.scan_manager.rest.max_retry_attempts': value out of range: '4294967296' (must be
between 1 and 4294967295)`. A file's errors are prefixed with its path. Also rejected: unknown keys
(`unknown config key: 'k' in sirius.memory.gpu`), keys that were removed (with what to do
instead), both keys of a mutually exclusive pair, a key that appears twice in one mapping, and a
second YAML document in the file. A key present with a null value counts as absent.

### Loading (C++ API)

```cpp
sirius_config config;
config.load_from_file("/path/to/config.yaml");  // Optional

// Or explicitly: read what the user wrote, then resolve it against a machine.
auto user     = sirius::config::read_user_config(yaml_text);
auto resolved = sirius::create_sirius_config(user, topology);
```

### Example Config File

```yaml
sirius:
  max_concurrent_queries: 1
  topology: { num_gpus: all }
  memory:
    gpu:
      usage_limit_fraction: 0.95
      reservation_limit_fraction: 1.0
      downgrade_trigger_fraction: 0.8
      downgrade_stop_fraction: 0.6
    host: { capacity_bytes: 25GB, initial_number_pools: 50, pool_size: 512, block_size: 1048576 }
    disk: { disk_id: 0, capacity_bytes: 1000000000000, downgrade_root_dirs: "/tmp/sirius_disk_memory" }
  executor:
    scan_manager:
      num_threads: 4
      backend: native
      uring_n_reactors: 4
      cache: { mode: cucs, eviction: lru }
    pipeline:     { num_threads: 4 }
    downgrade:    { num_threads: 1 }
    task_creator: { num_threads: 1 }
  operator_params:
    scan_task_batch_size:       805306368   # 768 MiB
    max_sort_partition_bytes:   0           # 0 = auto (33% GPU memory)
    sort_merge_mode:            auto        # auto | windowed | one_shot (see Sort Merge)
    hash_partition_bytes:       805306368   # 768 MiB
    concat_batch_bytes:         805306368   # 768 MiB
    max_build_hash_table_bytes: 805306368   # 768 MiB
    enable_dynamic_filter: true    # scan and join-edge runtime filters
    enable_dynamic_filter_multi_partition: true   # Bloom accumulation for multi-partition builds
    enable_dynamic_zone_map_filter: false  # optional parquet-read/native-post-decode min/max
    enable_dynamic_filter_row_group_pruning: true  # skip Parquet row groups outside a filter's keys
    dynamic_filter_domain_coverage_threshold: 0.9  # skip all filters for keys meeting known-domain coverage
    dynamic_filter_inlist_max_l2_fraction: 0.125  # hash-IN-list fraction of known probe-GPU L2 (0 = Bloom for non-small keys; 1.0 = full L2)
    dynamic_filter_keep_threshold: 0.9  # disable a scan's filtering when a split keeps > this fraction
    enable_pinned_zone_map_pruning: true  # capture and use per-chunk stats for pinned tables
    enable_runtime_size_estimation: false  # project total port input from upstream ratios
    enable_decimal_sum_stats_bound: true  # decide decimal and BIGINT SUM width from statistics at plan time
  telemetry:
    enable_quent: true
    output_directory: telemetry_data
    engine_name: siriusDB
```

## Memory Configuration

Sirius uses cuCascade for tiered memory management across GPU, Host (pinned), and Disk tiers. The `memory` section provides a high-level interface that maps to cuCascade's underlying memory space configs.

### Topology

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `num_gpus` | `all` or int | `all` | `all` uses every GPU visible to topology discovery (honors `CUDA_VISIBLE_DEVICES`). A positive count uses that many, and `0` means `all`. A negative count or any other value is an error. Mutually exclusive with `gpu_ids`. |
| `gpu_ids` | list of int | — | Non-empty list of unique, non-negative GPU device IDs. Mutually exclusive with `num_gpus`. |
| `gpus_per_query` | int | `0` (all) | How many GPUs each query is allocated at admission time. `0` uses all active GPUs. Values exceeding the active GPU count are clamped to the full set. |

### GPU Memory (`sirius.memory.gpu`)

Controls how much GPU VRAM Sirius claims and when it starts evicting data to host memory.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `usage_limit_fraction` | double | 0.95 | Fraction of total VRAM to use as Sirius's GPU memory capacity. The remaining 5% is left for the CUDA runtime, cuDF temporaries, and other GPU consumers. Mutually exclusive with `usage_limit_bytes`; configuration loading rejects both when both values are non-null. |
| `usage_limit_bytes` | bytes | — | Absolute VRAM limit. Mutually exclusive with `usage_limit_fraction`; configuration loading rejects both when both values are non-null. |
| `reservation_limit_fraction` | double (0,1] | 1.0 | Fraction of the GPU capacity (set by `usage_limit_*`) that can be reserved by pipeline tasks. Reservations are acquired before task execution and prevent overcommit. Mutually exclusive with `reservation_limit_bytes`; configuration loading rejects both when both values are non-null. |
| `reservation_limit_bytes` | bytes | — | Absolute reservation limit. Mutually exclusive with `reservation_limit_fraction`; configuration loading rejects both when both values are non-null. |
| `downgrade_trigger_fraction` | double (0,1] | 0.8 | Start evicting GPU-resident data to host when reserved memory exceeds this fraction of capacity. Must be greater than `downgrade_stop_fraction`. |
| `downgrade_stop_fraction` | double (0,1] | 0.6 | Stop evicting when reserved memory drops to this fraction of capacity. Must be less than `downgrade_trigger_fraction`; configuration loading rejects an invalid pair. |

The high-level GPU path keeps per-stream reservation tracking off. The
diagnostic control remains available only through the explicit low-level
`sirius.space.gpu[].per_stream_reservation` replacement surface.

### Host Memory (`sirius.memory.host`)

Controls pinned host memory pools. One pool group is created per NUMA node (auto-detected from hardware topology).

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `capacity_fraction` | double (0,1] | 0.9 | Pinned host memory capacity as a fraction of **each backing NUMA node's total RAM** (read from `/sys/devices/system/node/node<id>/meminfo`). Mutually exclusive with `capacity_bytes`; configuration loading rejects both when both values are non-null. Initialization fails if a node's capacity cannot be determined. |
| `capacity_bytes` | bytes (**> 0**) | — | Pinned host memory capacity **per NUMA node** as absolute bytes, allocated with `cudaMallocHost`. Mutually exclusive with `capacity_fraction`; configuration loading rejects both when both values are non-null. |
| `reservation_limit_fraction` | double (0,1] | 1.0 | Fraction of host capacity that can be reserved. Mutually exclusive with `reservation_limit_bytes`; configuration loading rejects both when both values are non-null. |
| `reservation_limit_bytes` | bytes | — | Absolute reservation limit. Mutually exclusive with `reservation_limit_fraction`; configuration loading rejects both when both values are non-null. |
| `downgrade_trigger_fraction` | double (0,1] | 0.9 | Start HOST memory reclamation above this fraction. Must be greater than `downgrade_stop_fraction`. File-cache reclaim needs no DISK tier and only frees cache memory above the prefetch reservation; spilling HOST repository data requires configured `downgrade_root_dirs`. |
| `downgrade_stop_fraction` | double (0,1] | 0.8 | Stop evicting when reserved memory drops to this fraction. Must be less than `downgrade_trigger_fraction`; configuration loading rejects an invalid pair. |
| `block_size` | bytes (**> 0**) | 1Mi | Size of each allocation block in the pool. Larger blocks reduce allocation overhead but waste memory on small allocations. |
| `pool_size` | int (**> 0**) | 128 | Number of blocks per pool. Total pool capacity = `block_size × pool_size`. |
| `initial_number_pools` | int | auto | When omitted, pre-allocate 10% of each backing NUMA node's total RAM, capped by host capacity and rounded down to whole pools (possibly zero). Requires discovered host RAM capacity. An explicit count overrides automatic sizing. Additional pools are created on demand. Initial host footprint = aligned `block_size × pool_size × initial_number_pools`. |

### Disk Memory (`sirius.memory.disk`)

Controls the disk spill tier. Data evicted from host memory is written here. Disk spilling is **disabled by default** (empty `downgrade_root_dirs`).

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `disk_id` | int | 0 | Identifier for the disk space. |
| `capacity_bytes` | bytes | 1Ti | Capacity bound for reservations / in-flight conversions, not a quota on stored spill files. The filesystem must have enough free space. |
| `downgrade_root_dirs` | string | "" | Directory path for spill files. **Must be set** to enable disk spilling. Use a fast local mount (NVMe preferred). |
| `allow_gds` | bool | false | Allow GPUDirect Storage (GDS) for spills on eligible mounts. By default, spills use io_uring. |

By default, raw and compressed `.hpln` spills use the shared **io_uring** context.
Sirius skips the GDS mount check and cuFile arena reservation for these spills.
The DISK space adopts its [shared I/O context](memory-management.md#disk-io-and-ownership)
on first conversion.

Set `allow_gds: true` to restore automatic selection per mount. If the cuFile driver
serves the filesystem under `downgrade_root_dirs` through GDS (ext4/xfs on NVMe,
GPFS, Lustre, WekaFS, BeeGFS, NFS), the space selects the shared **cuFile** context.
Other mounts keep using io_uring. Even on an eligible mount, cuFile can serve
individual files in compatibility mode.

The cuFile context needs a registered [arena per visible GPU](#scan_managercufile--local-cufile-reads-iocufileconfighpp).
For eligible spaces with GDS enabled, Sirius tries to reserve that arena on its GPUs
at startup, before creating the GPU memory pools. If cuFile context creation fails
at the first spill, cuCascade logs a warning and falls back to io_uring.

The existing `disk_id`, `capacity_bytes`, and `downgrade_root_dirs` keys and spill-file
layouts are unchanged. Apart from `allow_gds`, there are no DISK-backend or per-mount
reactor YAML settings, and no backend registration is required. `sirius.executor.scan_manager.backend`,
reactor counts and cache settings configure independent scan contexts, not this spill
default. The removed kvikIO backend is not available for reads or writes.

### Input-table compression (`sirius.compression`)

Simpatico compression is enabled by default when `pin_table` caches input tables on
the host or GPU. Use `CALL pin_table(..., compression => false)` to opt out for a specific
pin, or `SET pin_table_compression = false` for the session default. Matching table plans
in `input_plan_dir` override automatic selection; without one, a large enough table has each
chunk's plans chosen from type and sample after carrier narrowing, favoring plans a filtered
scan can decode in place (see [Compressed Pinning](compressed-pinning.md)). The size and actual
compressed-footprint gates below still apply.

| Key | DuckDB setting | Type | Default | Description |
|-----|----------------|------|---------|-------------|
| `enable_pin_table_compression` | `pin_table_compression` | bool | true | Default for `pin_table` calls that omit the `compression` argument. |
| `min_batch_size_bytes` | `pin_table_compression_min_batch_size_bytes` | bytes | 1Mi | Skip compression below this uncompressed batch size. `0` disables the size gate. |
| `max_compressed_fraction` | `pin_table_compression_max_compressed_fraction` | finite double >= 0 | 0.75 | Keep a compressed representation only at or below this fraction of the original batch size. `0` retains none; values above `1` deliberately permit expansion, primarily for testing encodability. |
| `min_table_device_fraction` | `pin_table_compression_min_table_device_fraction` | finite double >= 0 | 0.05 | Select plans automatically for a GPU-tier pin only when its uncompressed size (first chunk's bytes per row times the table's rows) is at least this fraction of the memory of the GPUs it pins to; store a smaller one uncompressed. Host pins and explicit table plans are not gated. `0` disables the gate. |
| `input_plan_dir` | `pin_table_input_compression_plan_dir` | string | "" | Optional directory of per-table Simpatico plan overrides. An empty path or no readable, nonempty matching file selects plans automatically. A selected plan that does not cover the pinned columns leaves the pin raw. |

The YAML loader and DuckDB `SET` surface reject negative, NaN, and infinite
`max_compressed_fraction` values instead of silently changing retention behavior.

### Spill compression (`sirius.compression`)

With spill compression on, a GPU batch the downgrade executor moves to the host or disk tier is
stored Simpatico-compressed and decoded on its way back to the GPU. Plans are chosen per column
from its type (see [Memory Management](memory-management.md#spill-compression)); no plan files are
involved. A batch that does not qualify, saves too little, or fails to encode spills
uncompressed. Compressed DISK spills use the same per-space ioctx as raw spills, with
unchanged `.hpln` layout. This I/O transport change does not change the settings below or
the process-wide SQL `spill_compression` semantics.

| Key | DuckDB setting | Type | Default | Description |
|-----|----------------|------|---------|-------------|
| `enable_spill_compression` | `spill_compression` | bool | false | Compress spilled batches. The setting applies to the whole process. |
| `spill_min_batch_bytes` | — | bytes | 64Mi | Spill batches smaller than this uncompressed. |
| `spill_max_compressed_fraction` | — | finite double >= 0 | 0.75 | A spilled batch stays compressed only at or below this fraction of its device size. A batch whose columns are freed as they encode (under per-thread tracking, one that owns its table) stays compressed regardless. Independent of the input-table `max_compressed_fraction`. |
| `spill_encode_reserve_fraction` | — | finite double >= 0 | 1.5 | The GPU headroom an encode reserves, as a fraction of the bytes it encodes. A batch whose columns are freed as they encode reserves it for each column as the column starts, encodes only if its largest column's share can be reserved (waiting up to 20 ms for other spills' columns to return theirs), and stores a column that gets no share as is; any other batch reserves it for the whole batch, as headroom beyond the batch itself. A batch that cannot reserve it spills uncompressed. A multi-column batch's encode peaks at about 0.7–1.1x of its size, a batch of one string column's at up to about 2.9x. `0` skips the check. |
| `spill_read_cache_max_bytes` | — | bytes | 64Mi | A row-range reader (the windowed merge) copies the compressed payload of a spilled host or disk batch to the device once, whole, when it is at most this size, and decodes every row range from that copy; a larger payload is read range by range. `0` disables the copy. |
| `spill_whole_decode_max_bytes` | — | bytes | 256Mi | The windowed merge decodes a spilled compressed batch whole, instead of window by window, when it has at most two merge windows of rows and decodes to at most this size; the run is then windowed by slices of the decoded batch. `0` always reads by row range. |

### How Downgrade Thresholds Work

Each memory tier uses a trigger/stop threshold pair to control data eviction:

```
  0%             downgrade_stop    downgrade_trigger     reservation_limit
  |─────────────────|─────────────────|────────────────────|───── capacity
       normal           hysteresis         evicting           denied
```

- Below `downgrade_stop`: normal operation, no eviction
- Between `stop` and `trigger`: no new evictions start, but in-flight evictions finish
- Above `downgrade_trigger`: actively evict data to the next lower tier
- Above `reservation_limit`: new reservations are denied (triggers OOM retry)

The gap between `trigger` and `stop` prevents oscillation — without it, evicting one batch could drop below trigger, then the next allocation re-triggers eviction.
Configuration loading enforces `0 < downgrade_stop_fraction < downgrade_trigger_fraction <= 1`
for both the high-level and low-level GPU and host surfaces. Missing or explicit-null
members retain their surface defaults before the pair is validated.

### Low-Level Explicit Memory Spaces (`sirius.space`) — advanced

> **Mutually exclusive with configured `sirius.memory` sub-blocks.** `sirius.space` is a low-level
> alternative that declares individual memory spaces directly, bypassing the high-level
> `sirius.memory` configurator. If any `sirius.space.{
  gpu, host, disk}` list is non-empty, the
> configuration loader rejects a simultaneous non-null `sirius.memory.{
  gpu, host, disk}` sub-block
> instead of silently ignoring it. A null memory sub-block is absent; a non-null mapping selects
> the high-level path even when the mapping is empty or its individual values are null. Empty
> `sirius.space` lists do not select the low-level path. This path is generally reserved for
> **low-level developer testing** — e.g. hand-placing spaces on specific devices/NUMA nodes. Most
> users should use `sirius.memory` instead.
>
> Note the key names differ from `sirius.memory`: capacities are `memory_capacity` (not
> `capacity_bytes`), and the GPU/host tiers key on `device_id` / `numa_id`.

Each tier is a **YAML sequence** of space configs. Byte fields accept suffixes; fractions are `[0,1]`.

#### `sirius.space.gpu[]` — one entry per GPU memory space

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `device_id` | int | -1 | CUDA device the space lives on. |
| `per_stream_reservation` | bool | false | Track reservations per CUDA stream (forced false unless set). |
| `reservation_limit_fraction` | double [0,1] | space default | Fraction of the space that may be reserved. |
| `downgrade_trigger_fraction` | double (0,1] | space default | Start evicting above this fraction. Must be greater than `downgrade_stop_fraction`. |
| `downgrade_stop_fraction` | double (0,1] | space default | Stop evicting below this fraction. Must be less than `downgrade_trigger_fraction`. |
| `memory_capacity` | bytes | space default | Absolute capacity of the space. |

#### `sirius.space.host[]` — one entry per host (pinned) memory space

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `numa_id` | int | -1 | NUMA node the pinned pool is bound to. |
| `reservation_limit_fraction` | double [0,1] | space default | Fraction of the space that may be reserved. |
| `downgrade_trigger_fraction` | double (0,1] | space default | Start evicting above this fraction. Must be greater than `downgrade_stop_fraction`. |
| `downgrade_stop_fraction` | double (0,1] | space default | Stop evicting below this fraction. Must be less than `downgrade_trigger_fraction`. |
| `memory_capacity` | bytes | space default | Absolute capacity of the space. |
| `block_size` | bytes | pool default | Allocation block size. |
| `pool_size` | int | pool default | Blocks per pool. |
| `initial_number_pools` | int | pool default | Pools pre-allocated at startup. |

#### `sirius.space.disk[]` — one entry per disk spill space

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `disk_id` | int | -1 | Identifier for the disk space. |
| `mount_path` | string | "" | Spill directory. |
| `memory_capacity` | bytes | space default | Reservation / in-flight conversion bound, not a stored-file quota. |
| `allow_gds` | bool | false | Set to `true` to allow GPUDirect Storage for spills on this disk, as with `sirius.memory.disk.allow_gds`. |

These spaces use the same [lazy DISK I/O default](#disk-memory-siriusmemorydisk),
independent of the scan contexts; the low-level YAML surface adds no I/O selection knobs.

```yaml
sirius:
#NOTE : do NOT also configure sirius.memory — the loader rejects both paths together.
  space:
    gpu:
      - { device_id: 0, memory_capacity: 40Gi, reservation_limit_fraction: 0.9 }
    host:
      - { numa_id: 0, memory_capacity: 32Gi, block_size: 1Mi, pool_size: 128 }
    disk:
      - { disk_id: 0, mount_path: /tmp/sirius_disk_memory, memory_capacity: 1Ti }
```

## Executor Configuration

**Files:** `src/exec/config.hpp`, `src/creator/config.hpp`

The `sirius.executor` block configures the thread pools and task scheduling. It has four
per-pool sub-blocks: `task_creator`, `pipeline`, `downgrade`, and `scan_manager`. The
`scan_manager` sub-block is large and is documented in
[Scan Manager & IO Configuration](#scan-manager--io-configuration) below.

The thread-pool sub-blocks use these common keys; pipeline affinity is the
hardware-derived exception described below:

In the default formulas, T counts logical CPU hardware threads and G counts configured GPUs.
See [Thread Pool Configuration](#thread-pool-configuration) for rounding, limits, and examples.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `num_threads` | int (**> 0**) | per pool (below) | Worker threads in the pool. |
| `cpu_affinity` | list of int | — | Cores to pin task-creator, downgrade and scan-manager threads. The `pipeline` pool has no `cpu_affinity` key: GPU pipeline affinity is the selected GPU's local cores. With `scan_manager.reserve_rest_reactor_cpus` (default), the pinned REST reactors' CPUs are removed from every pool. |

### `sirius.executor.task_creator`

Thread pool (fixed default `num_threads: 4`). Task creation
policy and within-branch priority are internal: Sirius currently creates tasks
on demand and prioritizes source-side pipelines first. Setting the environment
variable `SIRIUS_PRIORITY_DOWNSTREAM_FIRST=1` before Sirius starts reverses that
ranking, so pipelines closer to the result run first and consume what the scans
produced before more is read; any other value keeps source-first. The reversal
also ranks a join's probe-side scan ahead of its build-side scan. The former
`sirius.executor.task_creator.strategy` and
`sirius.executor.task_creator.priority_order` keys have been removed;
configurations that still contain either key must delete it.

### `sirius.executor.pipeline`

Thread pool only (default `num_threads: clamp(floor(3T/(8G)), 4, 8)` per GPU). No extra keys.

### `sirius.executor.downgrade`

Thread pool (default `num_threads: clamp(floor(T/(8G)), 1, 4)`) plus:

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `monitor_period` | duration (ms, **>= 0**) | 10 | Period of the memory-pressure monitor loop. Set to `0` to disable the monitor loop entirely. |
| `copy_chunk_bytes` | bytes | 1Gi | Copy granularity of GPU-to-host spills: copies are submitted every ~`copy_chunk_bytes`. `0` submits a batch's copies at once (cuCascade's built-in converter). |

HOST downgrade executors synchronously reclaim idle staging chunks from the scan manager's
default local ioctx's `fs_cache` before spilling repository batches or queued tasks. If a byte-target request
is still short after those workers finish, a forced pass reclaims additional unpinned,
non-loading chunks up to the remaining deficit, even if a future scan subscribes to them. That
includes the chunks of a `pin_table(..., tier => 'parquet')` pin, whatever the eviction settings:
the pin stays registered and later scans re-read those ranges from storage.
Only bytes above the cache's prefetch reservation (`scan_manager.cache.min_prefetching_budget_fraction`
of each HOST space) relieve HOST pressure: the executor reclaims and credits only those bytes,
from its own NUMA space, so the cache keeps at least its reservation. The credit is a
best-effort estimate: a concurrent cache evictor can return the overflow first, and the pass is
then still credited up to its snapshot (see [Scan](scan.md#host-downgrade-reclaim)). Reclaim
performs no disk writes
and needs no DISK tier. Without DISK, a HOST executor has nothing to convert repository batches
or queued tasks into, so it runs only the two cache passes. If its cache holds nothing above the
reservation, it backs off like any other non-viable executor. If the cache holds overflow but a
monitor request frees nothing (every chunk above the reservation is pinned by a reader or still
loading), the monitor waits before its next request: the wait starts at `monitor_period` and
doubles up to `max(monitor_period, 1 s)`. It resets as soon as a request frees memory or the
pressure clears. GPU executors, independent DISK spill contexts and routed remote ioctx caches
do not participate. This adds no configuration keys.

## Scan Manager & IO Configuration

**Files:** `src/scan_manager/config.hpp`, `src/sirius_config.cpp` (YAML parsing); the IO sub-configs are cuCascade's, under `cucascade/include/cucascade/io/`: `uring/config.hpp`, `rest/config.hpp`, `cufile/config.hpp`, `tls/config.hpp`, `cache/config.hpp`, `object_store_config.hpp`

The `sirius.executor.scan_manager` block configures the scan-metadata thread pool and the cuCascade IO layer that feeds the GPU scan operators.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `num_threads` | int (**> 0**) | max(18, eligible NUMA domains) | Shared metadata and Parquet-coalescing worker count. Explicit values must cover all eligible domains. |
| `cpu_affinity` | list of int | — | Cores to pin scan-manager threads to. |
| `backend` | enum: `native`, `cufile` | `native` | IO backend for reads. `native` uses cuCascade's native IO stack: io_uring for local paths and native REST (HTTP/1.1 over io_uring, with kTLS or user-space TLS) for `s3://`; `cufile` uses cuFile with compatibility/POSIX fallback for local regular files and keeps REST for `s3://`. S3 listing and globs always use REST. With several GPUs, cuFile runs one reactor group and one set of staging slots per GPU. `sirius` remains a deprecated alias of `native`. `backend: kvikio` and any `scan_manager.kvikio` block are rejected with an error to use `native`; they are not accepted as aliases. Values are lowercase. |
| `uring_n_reactors` | int (**> 0**) | 2 if T < 32, otherwise 4 | Number of uring read reactors, spread over the GPUs Sirius reads into: `max(1, uring_n_reactors / #GPUs)` per GPU. Every GPU also gets one write reactor, started by its first write, so reads never queue behind writes. Each reactor is one worker thread, pinned to the CPUs of the GPU's NUMA node, with its own io_uring ring and request queue, and allocates its own pinned staging from the host memory space of that NUMA node when it starts: 64 MiB of whole host blocks (at most 64 slots, at least one block). A device read goes to the least-backlogged read reactor of its GPU; host reads go to the least-backlogged read reactors. |
| `rest_n_reactors` | int (**>= 0**) | kTLS loaded: one per steered NIC IRQ CPU when there are fewer than 16, else clamp(floor(T/6), 4, 16); no kTLS: clamp(floor(T/6), 8, 16) | Number of REST reactors for object-store (`s3://`) reads, each one worker thread with its own io_uring ring and HTTP/1.1 connection pool. The count is per routed REST context and shared by all GPUs, not a process total: each distinct resolved object-store configuration (a different endpoint or credentials) builds its own context, so two resident configurations with `rest_n_reactors: 2` and `rest.max_connections: 64` hold 4 reactors and 256 connection slots. `0` sizes each pool from the egress NIC (`rest.interface`, else the default route's interface): when the NIC's queue IRQs are steered to a strict subset of its NUMA node's cores, one reactor per distinct IRQ CPU, each pinned to that CPU (`rest.pin_to_irq_cpus`); otherwise 2 unpinned reactors. A pinned reactor keeps its inherited scheduling priority unless `rest.raise_reactor_priority` is set. Pinning never widens the process's inherited CPU affinity. Unnamed, the count depends on whether cuCascade's topology reports kernel TLS loaded (`system_topology_info::kernel_tls.loaded`: the kernel `tls` module loaded or built in). With kTLS, when the egress NIC's queue IRQs are also steered to a strict subset of its NUMA node's cores on fewer than 16 CPUs, the count is the number of IRQ CPUs, at least 4 (the reactors are pinned round-robin onto those CPUs); otherwise it is clamp(floor(T/6), 4, 16). Without kTLS it is clamp(floor(T/6), 8, 16): user-space TLS costs the reactor threads CPU per byte. A named count, `0` included, is used as written. |
| `reserve_rest_reactor_cpus` | bool | true | Keep Sirius's own thread pools (GPU pipeline, scan manager, task creator, downgrade) off the CPUs the REST reactors pin to, so those CPUs carry only the NIC's interrupts and the reactors. The CPUs come from cuCascade's `planned_reactor_cpus` at startup; no effect when the reactors run unpinned. A pool whose configured `cpu_affinity` lies entirely on reactor CPUs keeps it, and a GPU pipeline executor whose GPU has no local core left in the pool keeps the pool's CPUs. A REST context first used from a restricted pool thread (e.g. a deferred Puffin read on a metadata worker) is built under the saved process startup mask, so it pins the same way while preserving the caller's CUDA and thread-local context. |
| `httpfs_external_file_cache` | bool | true | Whether DuckDB's external file cache (EFC) may keep what DuckDB reads through Sirius's S3 file system: bind-time footer reads, the footer-statistics pass with `sirius_analyze_parquet` and `pin_table`, and the CPU Parquet delete reader. With `false`, DuckDB requests the needed ranges and retains no EFC byte blocks; the probe stash and metadata caches remain separate, so a query that runs again in the same process fetches its footers from S3 again. With `true`, DuckDB may fetch an object no larger than its remote cache block (`external_file_cache_remote_max_block_size`, 2 MiB by default) whole, which after a footer probe requires another data GET when the whole-file range is not already in the stash, and it can serve a later read of the unchanged object from the cache; without it, a planning that reads an Iceberg Parquet position-delete file through the CPU reader can fetch the same bytes again. Set `false` for many small objects, where the extra GET after each footer probe costs more than reuse saves. ETag and size checks are unaffected, and so is DuckDB's `enable_external_file_cache` for other file systems. Taken when a file is opened: set it in the configuration the database starts with. GPU Parquet column-data reads use cuCascade directly and are not affected. |
| `cufile_bulk_read` | enum: `on`, `off` | `on` | Parquet read route of cuFile scans. `on` (`auto` is accepted as a spelling of it): one vectored device request per file per split (the bulk route REST scans take), which lets the cuFile lanes coalesce neighbouring column chunks; `off`: cuDF's general reader, one request per contiguous run of chunks. See [Coalescing and Sirius's scan](#scan_managercufile--local-cufile-reads-iocufileconfighpp). No effect on other backends. |
| `max_readahead_scans` | int | — (unset) | Scans the readahead may keep in flight, and the switch that runs it at all. See below. |
| `readahead_strategy` | enum: `eager`, `opportunistic` | — (unset) | When the readahead issues. Unset takes the serving backend's own preference: `eager` for object-store (REST) reads, `opportunistic` for local (uring) ones. Values are lowercase. |

Caching itself is configured in the [`cache`](#scan_managercache--read-path-caching-iocacheconfighpp)
sub-config below. cuFile cannot use `fs_cache` for scan readahead.
Neither `cache.mode: cucs` nor an explicit positive `max_readahead_scans`
creates a readahead manager without an eligible advertised backend. This also
excludes empty queries, cuFile-only queries and requested pinned caches that failed to build.
The readahead policies below apply only to eligible backends; routed REST reads retain their own policy.

`max_readahead_scans` has three states:

| Value | Effect |
|-------|--------|
| unset (default) | Defers to `cache`: with `mode` other than `none`, the budget is the backend's own `n_max_concurrent_scans`; with `mode: none` the readahead does not run. |
| `0` | The readahead does not run, whatever the cache mode. |
| `n > 0` | An eligible advertised backend runs readahead with a budget of `n`, whatever the cache mode. |

`readahead_strategy` works the same way, deferring to the backend rather than to the cache:

| Value | Effect |
|-------|--------|
| unset (default) | The serving backend's preference — `eager` for REST, `opportunistic` for uring. |
| `eager` | Every wake-up fills every free slot in the budget. An object-store round trip is dead time no matter what else is running, so only queue depth hides it. |
| `opportunistic` | One prefetch each time the executor deploys a task that is *not* a scan, i.e. only while the device is not already busy with the executor's own reads. A local device read competes with those, so issuing one mid-scan reorders the queue rather than adding throughput. |

When the readahead ends up `opportunistic` (either way), an *unset* `max_readahead_scans` schedules
against the pipeline pool's width rather than the backend's depth — one prefetch per non-scan
deployment is only useful while a pipeline thread could still pick up another scan. An explicit
`max_readahead_scans` wins over that substitution.

A query's local policy is selected from the serving backend publishing the widest budget.
A runtime budget additionally accounts for every backend touched by each split across all
queries. Demand reads borrow immediately; their debt pauses speculative prefetch. Events are
routed by query ID. A failed cache allocation gets one eviction retry before speculation yields.

Six optional nested sub-configs tune the individual backends, the cache, and the memory prefetcher:

### `scan_manager.uring` — io_uring backend (`io/uring/config.hpp`)

There are no static chunk-size or `readv`-fusion knobs. The worker chooses physical
operation sizes dynamically from backlog pressure, available slots, and the pinned block size.

```yaml
sirius:
  executor:
    scan_manager:
      uring:
        slices_per_pass: 4
        range_batch_slices: 8
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `n_max_concurrent_scans` | int (**>= 0**) | `pipeline.num_threads` | Readahead budget the local backend publishes, which an unset `max_readahead_scans` defers to. Unset derives it as the pipeline pool size (one scan per pipeline thread); under `opportunistic`, the default for local reads, the pipeline width is the budget the readahead schedules against. An explicit value wins, and an explicit `0` keeps the readahead off for local reads. An explicit `max_readahead_scans` overrides it. |
| `slices_per_pass` | int (**0..64**) | 4 | Most slices of the active request a reactor turns into physical reads per loop pass before it waits for a completion. A reactor works through one request at a time, in queue order; the default `4` keeps a single many-slice request (a whole-split prefetch, a wide demand read) deep — up to 4 slices per pass, bounded by the reactor's free staging slots — without letting one pass claim every free slot. `0` = no cap: keep going while every planned read finds a free staging slot (each reactor has at most 64). `1` expands one slice per pass, which holds such a request to a depth of 1-2 per reactor. |
| `range_batch_slices` | int (**>= 0**) | 8 | Most slices one queue entry holds when a host-only multi-range read (a whole-split prefetch, the DuckDB-native decoder's column-chunk set) is dispatched to the uring reactors: a local read does not prefer bulk I/O, so the read is queued as several entries of at most this many slices instead of one per reactor. Reads with a device destination are never split. `0` = no split. |

Sirius rejects a negative `range_batch_slices` and a `slices_per_pass` outside 0..64 when it loads the config, naming the
key. cuCascade does not re-check `slices_per_pass`: a value above 64 would simply behave as no cap, since a reactor has at most 64 staging slots.

### `scan_manager.rest` — REST / S3 backend (`io/rest/config.hpp`)

The native REST backend speaks HTTP/1.1 over io_uring; it does not use libcurl.
HTTPS endpoints use kernel TLS (kTLS) when the kernel accepts the session keys
and cuCascade's user-space TLS record layer otherwise. It requires Linux 6.1+ with
usable io_uring, for plain HTTP endpoints too: a container seccomp policy or
`kernel.io_uring_disabled` makes S3 unavailable, and there is no alternate
transport. kTLS additionally needs the `tls` kernel module; without it,
`tls.ktls: prefer` (the default) falls back to user space.

TLS trust is supplied by the resolved `object_store_config`: its
`ca_bundle_path` and `tls_verify` are applied to transport as well as signing.
Set a private CA with `ca_bundle_path` through `sirius_config::set_object_store_config()`.
A selected SQL secret keeps that path, but a secret cannot carry a CA itself.
Alternatively, set `NIX_SSL_CERT_FILE` / `SSL_CERT_FILE` / `SSL_CERT_DIR` in the process
environment; these apply when `ca_bundle_path` is empty. A usable `NIX_SSL_CERT_FILE`
takes precedence over `SSL_CERT_FILE`. With neither an explicit CA nor usable
process trust settings, trust falls back to the OpenSSL default store and system bundles.
Certificate verification is controlled by `tls_verify`, or by `VERIFY_SSL` on a selected
`SIRIUS_S3` secret. `scan_manager.object_store` and
`rest.ca_bundle_path` / `rest.tls_verify` are not YAML-loadable and are rejected.
The `rest.tls` block below controls protocol/offload policy only, not trust.

Sirius sets no transport defaults of its own: every default below is cuCascade's
`rest::config` default (the exceptions are `n_max_concurrent_scans`, `min_mtu` and
`max_connections`, which Sirius derives). Each key is range-checked when the config loads, as
are the cross-field rules that need no derived value (`max_segment_bytes` against
`min_segment_bytes`, the TLS version bounds and session-cache rule, and `queue_depth` against a
`max_connections` the file names), each naming the offending key. Once the derived values are in
place, the resolved block is checked with cuCascade's own `rest::config::validate()`, so
`queue_depth` against a derived `max_connections` fails when the configuration is resolved. Sirius
hands the resolved
`rest::config` to cuCascade inside a `rest_reactor::reactor_context`, which is
non-copyable and shared by the pool's reactors through a `shared_ptr`.

**Requests and retries**

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `n_max_concurrent_scans` | int (**>= 0**) | max(8, 2 × `pipeline.num_threads`) | Readahead budget the REST backend publishes, which an unset `max_readahead_scans` defers to. Unset derives it from the pipeline pool, since several splits per pipeline thread give an object-store prefetch time to land; an explicit value wins. |
| `request_timeout_s` | duration (s, **>= 0**) | 30 | Whole-exchange timeout of one control-plane request (HEAD / LIST / footer probe / warm-up); retries can extend a call's total time. Also the base of the presigned-URL TTL (this value plus 60 s). `0` = no limit on control requests, and presigned URLs then live 300 s. Data GETs use the stall detector instead. |
| `stall_speed_limit_bytes` | bytes (per second, **>= 0**) | 65536 | Stall detector for data GETs: a transfer that received fewer than `stall_speed_limit_bytes` × `stall_time_s` bytes during the last `stall_time_s` seconds fails and is retried. `0` disables the detector. |
| `stall_time_s` | duration (s, **>= 0**) | 30 | Window of the stall detector; `0` disables it. |
| `retry_backoff_base_ms` | duration (ms, **>= 0**) | 50 | Base of the exponential backoff between retries. |
| `retry_jitter_ms` | duration (ms, **>= 0**) | 50 | Random jitter added to each retry backoff. |
| `max_retry_attempts` | int (**>= 1**) | 10 | Attempt budget (the first attempt included) for transient transport failures and HTTP 408/429/500/502/503/504; `1` = no retry. |
| `max_auth_retry_attempts` | int (**>= 1**) | 3 | Async data attempt budget for HTTP 403 (an expired presigned URL); each attempt re-authorizes. Kept low so a genuine AccessDenied fails fast. Control requests treat 403 as terminal. |
| `honor_retry_after` | bool | true | Wait a numeric `Retry-After` instead of the backoff. |
| `footer_probe_bytes` | bytes (**<= 1Gi**) | 512Ki | Suffix-range window for the parquet footer probe. Must cover the footer, so err large. |
| `list_max_matches` | int (**> 0**) | 100000 | Cap on files a glob/listing may accumulate (throws "narrow the glob prefix", never truncates). |
| `list_max_scanned` | int (**> 0**) | 1000000 | Cap on objects a LIST sweep may scan across pages (throws, never truncates). |

**Physical GET sizing**

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `min_segment_bytes` | bytes (**> 0**) | 4Mi | Lower bound of the adaptive physical GET size. |
| `max_segment_bytes` | bytes (**>= `min_segment_bytes`**) | 16Mi | Upper bound of the adaptive physical GET size. |
| `merge_max_gap` | bytes | 512Ki | Logical cache/read-planner coalescing hint: the largest gap between two ranges still planned as one. `0` merges only adjacent ranges. It does not set physical GET segments. |

Each reactor sizes a physical GET as its queued backlog divided by its free
connections, clamped to [`min_segment_bytes`, `max_segment_bytes`]. Fragmented cache
fills are grouped only at whole cache-chunk boundaries so a chunk is never published
before all of its bytes arrive. Device reads stage through pinned CuCascade blocks that
stay owned through retries, the asynchronous H2D copy and its CUDA completion event,
so staging is proportional to the device work in flight.

**Connection pool** (libcurl parity)

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `max_connections` | int (**1..4096**) | 128 with kTLS loaded, 64 without | Keep-alive connections per reactor (one in-flight request each), not a process-wide cap. Unnamed, Sirius derives it from cuCascade's topology (`kernel_tls.loaded`), capped at half of `queue_depth` so a smaller named `queue_depth` stays valid; a named value wins. Past the point where the link is full, more connections only split the bandwidth into thinner streams; add reactors (`rest_n_reactors`) instead. |
| `conn_max_age_s` | duration (s, **>= 0**) | 20 | Idle cutoff of a pooled connection (curl's `CURLOPT_MAXAGE_CONN`): a connection idle for longer is closed and replaced when a request needs its slot, never in a sweep. Also the window in which the query-start warm-up skips a repeat of the bucket it warmed last (60 s when `0`). `0` = no idle cutoff. |
| `upkeep_http1` | bool | false | Send idle upkeep: while a reactor is idle, one zero-key `ListObjectsV2` per established connection every `upkeep_interval_ms`, staggered across the interval, so the endpoint does not idle-close the pool. Off by default, as libcurl's upkeep is a no-op on HTTP/1.1. |
| `upkeep_interval_ms` | duration (ms, **>= 0**) | 15000 | Upkeep period; only acts with `upkeep_http1`. `0` disables upkeep. |
| `connect_timeout_ms` | duration (ms, **> 0**) | 3000 | Bound of one connection's TCP connect plus TLS handshake (curl's `CONNECTTIMEOUT`). |
| `dns_ttl_s` | duration (s, **> 0**) | 60 | DNS answer lifetime. Answers are refreshed ahead of expiry on a resolver thread shared by the pool, so a reactor never blocks on a lookup. IP literals bypass the resolver. |
| `dns_accumulate` | bool | false | Union fresh answers with the previous ones (aged out after 5 minutes) instead of replacing them, so connections spread over more front-end addresses over time. |
| `dns_max_addresses` | int (**1..4096**) | 64 | Addresses kept per host. |
| `keepalive_idle_s` | duration (s, **> 0**) | 60 | TCP keepalive (always on): idle time before the first probe. |
| `keepalive_interval_s` | duration (s, **> 0**) | 60 | TCP keepalive: time between probes. |
| `keepalive_count` | int (**>= 0**) | 0 | TCP keepalive: probes before the connection is dropped; `0` = kernel default. |
| `min_mtu` | bytes (**0..65607**) | the egress NIC's MTU when above 1500 (jumbo frames), else 0 | Reject connections whose effective MTU is below this many bytes. `0` = off. Unnamed, Sirius derives it from cuCascade's topology: the MTU of the egress NIC (`rest.interface`, else the default route's interface) when that is a jumbo-frame MTU, otherwise `0`; a named value, `0` included, wins. See below. |
| `mtu_reject_max_attempts` | int (**>= 1**) | 8 | Consecutive `min_mtu` rejections of one request after which the connection is accepted anyway. |
| `close_with_rst` | bool | true | Close every socket with an RST (`SO_LINGER {on, 0}`), so none lingers in `TIME_WAIT` / `FIN_WAIT`. |

At query start Sirius warms the REST pool of each bucket the query reads: every reactor
sends one zero-key `ListObjectsV2` (`list-type=2&max-keys=0`) per idle connection slot,
each on a fresh connection, so TCP, TLS and HTTP are validated and the pool is hot before
the reads arrive. The suppression remembers only the last bucket warmed per REST context
(one per resolved object-store configuration, so buckets that share credentials and endpoint
share it): a repeat of that bucket within `conn_max_age_s` is skipped, but alternating buckets
A, B, A warms A again. Warm-up failures are logged at debug level and never fail a read.
Nothing else is sent while idle unless `upkeep_http1` is on, and nothing reconnects en masse
(not after warm-up, not at a query's end, not on a DNS refresh).

`min_mtu` exists for jumbo-frame networks, where some connections of a pool may
negotiate small TCP segments, which costs per-byte decryption time. Right after the TCP
connect, the effective MTU is `TCP_MAXSEG` + 40 (IPv4) or 60 (IPv6) header bytes, + 12
with TCP timestamps; a connection below `min_mtu` is reset and the next DNS address is
tried, up to `mtu_reject_max_attempts` times per request, after which the connection is
accepted. Unnamed, the check is on only for a jumbo-frame NIC, at that NIC's own MTU (for
example 9000), and off for a standard-MTU NIC or without NIC information. The REST counters
(`rest_ioctx::stats()`) report `mtu_rejects`, `mtu_fallbacks` and the smallest and largest MSS
observed.

**Transport and placement**

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `receive_buffer_bytes` | bytes (**16Ki..4Mi**) | 256Ki | Per-connection header / scratch buffer and the cap of one direct body receive. |
| `queue_depth` | int (**>= 2 × `max_connections`, <= 32768**) | 1024 | Submission-queue entries of each reactor's io_uring ring (one primary and one cancel entry per connection). Raise it with `max_connections` above 512. |
| `wait_mode` | enum: `epoll`, `uring` | `epoll` | How an idle reactor blocks: `epoll_pwait2` over its wake-up eventfd, retry timer and ring fd, or one `io_uring_submit_and_wait_timeout` per pass. |
| `iowq_max_unbound` | int (**>= 0**) | 0 | io-wq unbound-worker cap of each reactor's ring (used by kTLS receives placed on io-wq); `0` = kernel default. |
| `fan_out` | int (**>= 1**) | 2 | Number of least-backlogged reactors one read is split across. With a positive `rest_n_reactors`, a value above it is rejected unless it is the default 2, which is clamped to a one-reactor pool; with `rest_n_reactors: 0` it is clamped to the NIC-sized pool. |
| `interface` | string | "" | Egress interface whose queue IRQs size the pool when `rest_n_reactors: 0` and place (pin) its reactors; empty = the default route's interface. |
| `pin_to_irq_cpus` | bool | true | Pin reactors to the NIC's IRQ CPUs when the IRQs are steered to a strict subset of the NIC node's cores. With a positive `rest_n_reactors` the configured count is pinned round-robin over those CPUs. Pinning leaves the reactors' scheduling class and nice value as inherited. |
| `raise_reactor_priority` | bool | false | Opt-in: raise each pinned reactor to the highest priority the process may set (`SCHED_FIFO` where `CAP_SYS_NICE` or `RLIMIT_RTPRIO` permits, else the lowest permitted nice value). Unpinned reactors are never raised. Off by default because a `SCHED_FIFO` reactor can starve other work pinned to the same IRQ CPU, and the measured throughput gain is within noise. |

The remaining `rest::config` fields — `max_recv_iovecs`, `recv_waitall`, `sqpoll`,
`single_issuer`, `defer_taskrun`, `register_ring_fd`, `iowq_max_bound`,
`copy_poll_interval`, `hold_slot_during_copy`, `so_rcvbuf`, `so_sndbuf`, `busy_poll_us`,
`tcp_user_timeout_ms`, `footer_resolve_max_inflight` and `footer_resolve_stash_budget` —
are not YAML-loadable and keep their cuCascade struct defaults.

#### `scan_manager.rest.tls` — TLS protocol and offload policy (`io/tls/config.hpp`)

All enum values are lowercase. Certificate/hostname verification stays enabled by
default; configure trust through `object_store_config`, not this block.
`verify`, `ca_file`, `ca_dir`, and `ca_blob` under `rest.tls` are rejected.
The error for `verify` points to `VERIFY_SSL` / `tls_verify`. The errors for `ca_*`
point to `ca_bundle_path` or the process trust environment.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `ktls` | enum: `prefer`, `require`, `disable` | `prefer` | Try kernel TLS then fall back to user space (counted as a kTLS fallback); `require` fails the connection if kTLS cannot be installed; `disable` never requests it. |
| `user_space_rx` | enum: `record_layer`, `library` | `record_layer` | Built-in AES-GCM receive record layer or the TLS library's receive path. Unsupported suites use the library path. |
| `min_version` | enum: `tls1.2`, `tls1.3` | `tls1.2` | Minimum TLS version. |
| `max_version` | enum: `tls1.2`, `tls1.3`, `auto` | `auto` | Automatic maximum considers kTLS and kernel re-key support, plus `allow_tls13_without_rekey`; with kTLS disabled, automatic permits TLS 1.3. Must not be below the minimum. |
| `recv_placement` | enum: `automatic`, `inline`, `iowq` | `automatic` | Where kTLS body decryption runs: io-wq on EC2 (by DMI vendor) and inline elsewhere by default. `iowq` is bounded by `rest.iowq_max_unbound`. |
| `expect_no_pad` | bool | true | Request the TLS 1.3 kTLS no-padding receive optimization. |
| `session_cache` | bool | false | Enable the client TLS session cache, shared by the reactors of a pool; useful for stores that resume sessions. It is effective for TLS 1.2 sessions and for TLS 1.3 sessions of `user_space_rx: library` connections only: kTLS and the built-in record layer consume TLS 1.3 session tickets without handing them to the TLS library. |
| `session_cache_per_endpoint` | int (**>= 0**; **> 0** with `session_cache: true`) | 256 | Maximum cached TLS sessions per endpoint when the cache is enabled. |
| `max_connection_bytes` | bytes | 64Gi | Retire a connection at check-in after this many bytes, limiting KeyUpdate exposure. `0` disables the bound. |
| `ciphersuites` | string | TLS 1.3 AES-128/256-GCM | TLS 1.3 suites in OpenSSL syntax (`TLS_AES_128_GCM_SHA256:TLS_AES_256_GCM_SHA384` by default). |
| `cipher_list` | string | TLS 1.2 ECDHE + AES-128/256-GCM | TLS 1.2 ciphers in OpenSSL syntax; the default includes ECDSA and RSA authentication. |
| `groups` | string | "" | Key-exchange groups in library syntax; empty keeps the library default. |
| `sni_override` | string | "" | Send this SNI name and verify the certificate against it instead of the endpoint host. Does not disable verification. |
| `allow_tls13_without_rekey` | bool | true | Permit TLS 1.3 on kernels without kTLS TLS 1.3 re-key support; a KeyUpdate then requires reconnection. |

The YAML loader intentionally leaves the TLS fields `alpn_http11`, `client_cert_file`,
`client_key_file` and `keylog_env` at their cuCascade struct defaults; they are not
YAML-loadable.

For example, tune transport independently of the credentials supplied by a secret
or the programmatic object-store config — here a NIC-sized, IRQ-pinned pool on a
jumbo-frame network:

```yaml
sirius:
  executor:
    scan_manager:
      backend: native
      rest_n_reactors: 0        # one pinned reactor per NIC IRQ CPU when IRQs are steered
      rest:
        interface: eth0
        max_connections: 64
        fan_out: 2
        min_segment_bytes: 4Mi
        max_segment_bytes: 16Mi
        min_mtu: 8000
        connect_timeout_ms: 3000
        tls:
          ktls: prefer
          user_space_rx: record_layer
          recv_placement: automatic
```

### `scan_manager.cufile` — local cuFile reads (`io/cufile/config.hpp`)

Select cuFile with the existing `backend` key. The default remains `native`.
This backend reads local and network-filesystem regular files (for example IBM Storage
Scale / GPFS) into GPU memory through cuFile (GPUDirect Storage). `s3://` reads, listing
and globs still use native REST. The context has one reactor per GPU, and each device read
is routed to the reactor of its destination GPU.

A reactor owns two sets of `lanes` lanes, one reading and one writing. A lane is a thread
that takes a `lane_bytes` slot of registered GPU memory per segment and blocks in one
synchronous `cuFileRead` / `cuFileWrite` at a time, so `lanes` is the GPU's read depth (and
its write depth). A device read is cut into 4 KiB-aligned segments of at most one slot; a
lane reads a segment into its slot (never past the end of the file) and copies the wanted
bytes into the destinations device-to-device, on a stream of the segment's own; a
completion thread gives the slot back once the copies are done, while the lane goes on
reading into another slot. Host reads go through a host-only io_uring reactor that needs
no staging memory.

<!-- scan-cufile-example -->
```yaml
sirius:
  topology:
    num_gpus: 1
  executor:
    scan_manager:
      backend: cufile
      cache: { mode: none }
      cufile:
        lanes: 32                     # synchronous cuFile reads in flight per GPU
        lane_bytes: 8MiB              # the most one cuFile read moves
        coalesce_gap_bytes: 1MiB
        coalesce_gap_ratio: 0.15
        read_slots_per_lane: 2        # read slots per lane: one reading, one draining its copies
        register_per_slot: true       # one cuFile registration per slot (96 per GPU)
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `lanes` | int (**> 0**) | 32 | Lanes in each of a GPU's two lane sets (one reads, one writes). Each lane keeps one synchronous cuFile call in flight, so this is the GPU's queue depth (Little's law: depth ≈ throughput × latency / read size). |
| `lane_bytes` | bytes (**> 0, multiple of 4KiB**) | 8MiB | A lane's slot of registered GPU memory: the most one cuFile call moves. Larger device reads are split into segments of this size so several lanes read them at once. Keep it at most cuFile's `max_direct_io_size_kb`. |
| `coalesce_gap_bytes` | bytes | 1MiB | Neighbouring device slices of one vectored read share one `cuFileRead` when the gap between them is at most this many bytes (the gap is read and dropped). `0` coalesces only contiguous slices. |
| `coalesce_gap_ratio` | fraction in [0, 1] | 0.15 | Most of such a read that may be gaps. |
| `read_slots_per_lane` | int (**> 0**) | 2 | Read slots in the arena per read lane. A slot stays taken until the copies out of it are done, so 2 lets a lane read again while its last copies drain; 1 shrinks the arena by a third. The arena, `(read_slots_per_lane + 1) × lanes × lane_bytes`, must be representable. |
| `register_per_slot` | bool | true | Register every arena slot with cuFile on its own (`(read_slots_per_lane + 1) × lanes` registrations per GPU) instead of the arena as one buffer. GPFS / WekaFS userspace RDMA keeps a read direct only while its registration has no other I/O in flight. |
| `high_priority_copies` | bool | true | Run the copies out of the lane slots on streams at the GPU's greatest priority, so they are not queued behind the caller's compute (e.g. Parquet decode); a lane holds its slot until its copy has drained. |
| `async_copies` | bool | true | Hand a read's slot-to-destination copies to the GPU's completion thread, which frees the slot once they finish, so a lane only blocks in `cuFileRead`. `false`: the lane waits for its copies before its next read. |
| `copy_poll_us` | int (**> 0**) | 10 | Microseconds the completion thread sleeps between polls while none of the copies it watches has finished. |
| `devices` | list of CUDA ordinals | empty | GPUs the context serves, one reactor and one arena each. Empty means the GPUs Sirius reads into (not every visible GPU). Ids must be non-negative, unique, and exactly the GPUs Sirius reads into, in any order (scans are placed on every one of them, and a device read on a GPU the context does not serve fails); startup fails otherwise. |

Unknown keys are rejected, including the keys of the previous cuFile pool
(`reactors_per_device`, `staging_*`, `max_inflight`, `gds_threshold`, `compat_mode`,
`fused_reads`, `host_batch`, ...) and `scan_manager.cufile_n_reactors`.

cuFile cannot fill fragmented pinned-cache destinations, so it never arms `fs_cache`
or scan readahead, **even with `cache.mode: cucs`**. Neither `max_readahead_scans` nor
`readahead_strategy` enables it.
`cufile.n_max_concurrent_scans` is intentionally not a YAML setting: cuFile cannot
publish a usable cache/readahead budget. Tune read concurrency with `cufile.lanes`
instead.

**Arena memory.** Each GPU's lane slots are one arena of
`(read_slots_per_lane + 1) × lanes × lane_bytes` (768 MiB with the defaults: 64 read
slots and 32 write slots of 8 MiB), `cudaMalloc`ed outside RMM, registered with cuFile
(96 registrations per GPU with the defaults, or one with `register_per_slot: false`) and
kept for the life of the process. Lanes take registered slots before any whose
registration failed. Sirius reserves the arena at startup **before** the GPU memory pools
are created, so it comes on top of `sirius.memory.gpu.usage_limit_*`; on a small GPU,
lower the usage limit, `lanes`, `lane_bytes` or `read_slots_per_lane`. With
[`allow_gds: true`](#disk-memory-siriusmemorydisk) on a GDS mount, the DISK tier uses
a second cuFile context with cuCascade's defaults over every visible GPU. An arena belongs to
the GPU, not to a context: it serves every context on the GPU that it covers (at least as
many lanes, read slots and slot bytes, registered the same way), and their lanes share its
slots. A context it does not cover gets an arena that covers both (logged as a warning);
contexts still on the old one keep it until they stop. When a DISK space allows GDS on a
GDS mount, Sirius also reserves, ahead of the pools, an arena covering the DISK context's
shape (768 MiB with cuCascade's defaults), also with the native scan backend: with the
default `cufile` block the scan arena already covers it. That spill reservation is
optional. If it fails, startup goes on with a warning; the first spill through cuFile
tries again and spills through io_uring if that fails too. It is skipped (with a warning)
when `register_per_slot` differs from the DISK context's (`true`), since replacing the scan
arena would leave the scan context to allocate again after the pools. A GPU Sirius does not read into
still costs the DISK context an arena (768 MiB) at the first spill, from whatever the pools
left free; restrict the visible GPUs (`CUDA_VISIBLE_DEVICES`) to avoid that.

**Coalescing and Sirius's scan.** Coalescing happens inside one vectored request, so
`scan_manager.cufile_bulk_read` (default `on`) sends cuFile Parquet scans down the
bulk route: every column chunk a split reads from a file goes into its own device buffer
through ONE vectored request, and cuDF's hybrid scan reader decodes from those buffers (the
route REST scans always take). With `off`, cuDF's general Parquet reader issues one
`device_read_async` per contiguous run of column chunks; each run is its own request, so
runs are split into segments but never coalesced with each other. Both routes apply the
same row filter and return the same rows. Reader-position Iceberg delete filtering needs
the general route, so scans on the bulk route use interval deletion instead, exactly as
REST scans do.

**Requirements and failures.** The context needs libcufile with an openable driver
(cuFile's compatibility mode is enough to run, without GPUDirect transfers) and a usable
io_uring; otherwise startup fails rather than rerouting to another backend. A file cuFile
cannot register still opens; its device reads and writes go through a pinned host bounce
buffer of the lane (`pread` / `pwrite`, at most 1 MiB at a time) instead of cuFile.

**Read concurrency.** A Sirius GPU worker reads one split at a time: it waits for the
work already queued on its stream, starts one vectored read per file of the split (up to
32 files at once) and waits for them. The waiting keeps a read from holding arena slots while
the stream still decodes the previous split. With one coalesced window per file, the
cuFile reads in flight on a GPU are therefore at most the workers' files in flight, which
is below `lanes` for small splits; there is no cuFile scan readahead.

**IBM Storage Scale checklist.** On GPFS only the synchronous `cuFileRead` /
`cuFileWrite` take the RDMA path, which is why the lanes use them.

1. `gdscheck -p` lists IBM Storage Scale with a GDS mode (dmabuf / peermem), not only
   `compat`.
2. Cluster: `mmchconfig verbsRdma=enable,verbsRdmaSend=yes,verbsGPUDirectStorage=yes`
   and `verbsPorts` naming the client's RDMA ports.
3. `cufile.json`: a non-empty `rdma_dev_addr_list`, `use_poll_mode: false`, and
   `max_direct_io_size_kb` at least `lane_bytes`. 16384 (16 MiB) is its maximum and
   default.
4. `nvidia_peermem` is loaded, or DMA-BUF is enabled.
5. **CPU architecture:** IBM documents Storage Scale GDS clients as x86 only. On an
   aarch64 node (Grace / GB200), confirm support first. Otherwise every GPFS read runs
   in cuFile compatibility mode (a host bounce).

**cuFile logging.** `libcufile` can create `cufile.log` in the working directory.
Configure its `logging.level` and `logging.dir` in a cuFile JSON file, selected with
`CUFILE_ENV_PATH_JSON` **before starting the process / first cuFile initialization**
(otherwise cuFile uses `/etc/cufile.json` and its defaults). For example, save this as
`/absolute/path/to/cufile.json`:

```json
{"logging": {"level": "ERROR", "dir": "/tmp"}}
```

```bash
export CUFILE_ENV_PATH_JSON=/absolute/path/to/cufile.json
```

Use a more verbose level such as `TRACE` only when diagnosing transfer mode; verbose
logging can affect performance. This is cuFile configuration, not a Sirius YAML setting.

### `scan_manager.cache` — read-path caching (`io/cache/config.hpp`)

Everything about read-path caching lives in this one block — rather than a mode on the
scan manager and the cache's tunables in a sibling block.

```yaml
sirius:
  executor:
    scan_manager:
      cache:
        mode: cucs
        eviction: lru
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `mode` | enum: `none`, `os`, `cucs` | `cucs` | Which cache the read path goes through. `sirius` is a deprecated alias of `cucs`, still accepted. Values are lowercase. |
| `eviction` | enum: `idle`, `lru` | `lru` | What retires an idle chunk from the prefetching cache. Only meaningful under `mode: cucs`. Values are lowercase. |
| `eviction_threshold_fraction` | double [0,1] | 0.8 | Start evicting when pinned host-memory allocations (by any user) reach this fraction of capacity. |
| `min_prefetching_budget_fraction` | double [0,1] | 0.05 | Floor of the pool reserved for prefetching. |

For the native local backend, `mode: none` bypasses every cache (`O_DIRECT`, no
prefetching cache), `mode: os` reads through the kernel page cache, and `mode: cucs`
reads `O_DIRECT` into cuCascade's pinned prefetching cache (`fs_cache`). REST can also
use `fs_cache` under `cucs`. cuFile never attaches `fs_cache` or runs scan
readahead, regardless of this mode; cuFile registers the file's `O_DIRECT` descriptor
when the filesystem gives one, whatever the cache mode.

Sirius enables `mode: cucs` with `eviction: lru` by default, including when no YAML
file is supplied. Set `cache: { mode: none }` to disable it. Cached chunks use the
existing pinned host-memory pool. With `max_readahead_scans` unset, read-ahead uses the
serving backend's budget: max(8, 2 × `pipeline.num_threads`) for REST and `pipeline.num_threads`
for local uring (an explicit `uring.n_max_concurrent_scans: 0` keeps it off).

`eviction: lru` keeps idle chunks for reuse and sweeps them, in request-creation order, once
pinned host allocations pass `eviction_threshold_fraction`; `eviction: idle` drops each chunk as soon as
it goes idle, making the cache a prefetch staging area sized for the reads in flight rather
than for reuse.

Those two knobs derive the settings below, which are therefore **not** individually settable from YAML:

| Derived setting | Derived from |
|-----------------|--------------|
| `uring.use_odirect` | `mode` — true for everything but `os` |
| whether the prefetching cache is armed | `mode` — only under `cucs`, and only for a backend that supports `fs_cache` (not cuFile) |
| `dispose_on_idle` | `eviction` — true under `idle` |
| the readahead's default budget | `mode` — the readahead does not run under `none`; see [`max_readahead_scans`](#scan-manager--io-configuration) |

### `scan_manager.object_store` — programmatic S3 config (`io/object_store_config.hpp`)

This is a C++ configuration reference, **not a YAML block**.
`scan_manager.object_store` in YAML is rejected: supply
`cucascade::io::object_store_config` through
`sirius_config::set_object_store_config()`, or use
`CREATE SECRET (TYPE SIRIUS_S3, ...)`. A matching SQL secret takes precedence
over this fallback; an invalid matching secret is an error, not a reason to fall
back. See [S3 authorization](scan.md#s3--object-store-backend).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `endpoint` | string | "" | S3 endpoint URL, including `http://` or `https://`. Input paths remain `s3://bucket/key`; raw HTTP(S) input URLs are unsupported. |
| `region` | string | "" | AWS signing region. |
| `access_key` / `secret_key` | string | "" | Static credentials. |
| `session_token` | string | "" | STS session token for temporary credentials. |
| `signing_mode` | enum: `presigned`, `header` | `presigned` | SigV4 form: auth in the URL query or in signed headers. |
| `s3_transport` | enum: `auto`, `http`, `https`, `rdma` | `auto` | Transport selection; `https` aliases `http`. HTTP versus HTTPS comes from the endpoint scheme. |
| `ca_bundle_path` | string | "" | PEM CA bundle for the REST endpoint; empty uses the process trust environment, then the TLS provider's default trust. |
| `tls_verify` | bool | true | Certificate and hostname verification. Disable only for development endpoints. Applied with the CA bundle on top of the REST TLS policy. |

### `sirius.executor.scan_manager.preparation`

These settings are loaded at initialization. Metadata jobs default to a limit of 4096; DV jobs have no configured count cap by default. `0` disables either job limit. `coordinator_workers: 0` selects dedicated coordinator threads; other count limits must be positive integers. Control limits default to the scan worker count, N (`scan_manager.num_threads`); `lookahead_batches` defaults to 2. Timing values accept suffixes such as `20ms` or `1s`; bare integers are milliseconds.

| Key | Default | Description |
|---|---|---|
| `max_inflight_metadata_jobs` | 4096 | Maximum submitted metadata preparation jobs across the query, including queued work. `0` means unlimited. Completion returns the job slot. |
| `max_inflight_dv_jobs` | unlimited | Maximum DV preparation jobs holding temporary-memory permits, including queued work. Omitted or `0` imposes no configured count cap. Admission may grant fewer permits when HOST memory is insufficient. |
| `lookahead_batches` | 2 | Per-scan preparation target in multiples of `scan_task_batch_size`, using decoded read-column bytes, including predicate-only columns. Results, retained coalescer input, and published batches stay charged until downstream takes the batch. Already submitted jobs may overshoot the target. |
| `native_reader_workers` | 2 | Native-reader worker threads per scan manager, started lazily at the first native reservation. Positive and independent of metadata workers and GPU count. |
| `max_native_readers` | 64 | Reader slots shared by all attempts within that manager. Must be at least `native_reader_workers`; an attempt reserves its full group before any reader starts. |
| `coordinator_workers` | 1 | Shared coordinator workers per scan manager, started lazily. `0` uses one dedicated coordinator per asynchronous-coalescing or reader attempt. Parquet/Iceberg attempts also use independent coordination; synchronous-only metadata attempts retain query-owner coordination. |
| `max_control_work` | N | Maximum coordinator actions per iteration. |
| `drain_quantum` | N | Maximum coalescing work per result advancement. |
| `partial_batch` | enabled | Partial-publication policy. An omitted or empty block uses the defaults below. |
| `partial_batch.min_fill_percent` | 50 | Minimum retained size as a percentage of the normal batch target for early publication. Integer from 1 to 100. Uses the coalescer's batch-size accounting. |
| `partial_batch.min_residence` | 50 ms | Minimum age before early publication. Also requires the size threshold and no batch from this scan waiting for downstream consumption. Must be positive. |
| `partial_batch.max_residence` | 2 s | Maximum wait for more metadata, even below the size threshold or with a batch waiting downstream. Must be at least `min_residence`. Output backpressure and scheduling can delay publication. |
| `interrupt_check_interval` | 10 ms | Maximum wait between interruption checks while preparation is idle. Must be positive. Draining an active read can take longer. |

Both residence times start when the first input enters an empty accumulator; later arrivals do not reset them. Normal full-batch, compatibility-boundary, final-flush, and window-progress publication still apply. Downstream consumption means taking the batch from the connector, not completing GPU execution. To express a fixed time limit, set both residence values to the same duration.

A file with a DV currently reads its footer and prepares its DV in the same job, so it uses a metadata job slot and a DV permit. The metadata limit does not size the DV reservation: admission reserves retained results plus K temporary workspaces, where K is bounded by the DV unit count, `scan_manager.num_threads`, and the DV limit when nonzero. Insufficient HOST memory may reduce K further. Neither setting changes the worker thread count. The previous `max_inflight_jobs` key is no longer accepted; use `max_inflight_metadata_jobs`.

```yaml
sirius:
  executor:
    scan_manager:
      preparation:
        max_inflight_metadata_jobs: 4096
        max_inflight_dv_jobs: 0
        coordinator_workers: 1
        native_reader_workers: 2
        max_native_readers: 64
        lookahead_batches: 2
        max_control_work: 4
        drain_quantum: 4
        partial_batch:
          min_fill_percent: 50
          min_residence: 50ms
          max_residence: 2s
        interrupt_check_interval: 5ms
```

### `scan_manager.memory_prefetcher` — background host→GPU upload of pinned-cache scan splits (`scan_manager/config.hpp`)

Overlaps the host→GPU upload of queued pinned-cache scan splits with compute:
worker threads walk the pending splits in scan execution order and convert
resident batches to GPU tier ahead of task execution, gated on GPU memory
headroom (see `scan_manager/memory_prefetcher.hpp`). Disabled by default. Background memory
prefetch runs only when the query has exactly one eligible GPU after admission filtering.
Workers use that device's reservations and exclusive stream leases, releasing leases before
parking. With multiple eligible GPUs, scan tasks perform their own uploads on their assigned
devices; independent background placement could conflict with a task's already selected device.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enable` | bool | false | Master switch for the prefetcher. |
| `num_threads` | int (**> 0**) | 2 | Prefetch worker threads; each acquires an exclusive stream lease for a sweep and returns it before parking. |
| `min_free_fraction` | double [0,1] | 0.4 | Keep at least this fraction of the GPU space free after each prefetch; conversions (and their reservations) are only attempted above this floor. |
| `poll_interval_ms` | duration (ms, **> 0**) | 2 | Worker sweep interval while waiting for headroom / new splits. |
| `drain_quiet_ms` | duration (ms) | 100 | A connector counts as actively draining until this long passes since its last pop. One worker may prefetch it tail-first, leaving four batches at the head for scan tasks; other workers skip it. Must exceed the scan's inter-pop interval. |

### Programmatic S3 credentials

S3 credentials are not YAML-loadable. Use `CREATE SECRET (TYPE SIRIUS_S3, ...)` for SQL-managed credentials, or set an in-memory `io::object_store_config` through `sirius_config::set_object_store_config()` before initializing the scan manager. A matching secret takes precedence over this programmatic fallback. YAML containing `sirius.executor.scan_manager.object_store` is rejected.

## Operator Parameters

**File:** `src/sirius_config.hpp` — `operator_params` struct

The four batch/partition sizes (`scan_task_batch_size`, `hash_partition_bytes`,
`concat_batch_bytes`, `cross_join_task_bytes`) share one built-in default. Without an
explicit GPU capacity in YAML, it is computed at startup as
`clamp(smallest visible physical GPU memory / 40, 512 MiB, 5 GiB)` (800 MiB when no
GPU is visible). When the active YAML memory path explicitly caps GPU capacity, the
default is narrowed to
`min(physical-memory default, max(1 byte, smallest resolved GPU capacity / 40))`.
`max_build_hash_table_bytes` defaults to **8× the startup-resolved
`hash_partition_bytes`**, including an explicit YAML partition size.
`max_build_probe_resident_bytes` defaults independently to **8× the batch default**.
An explicit value for either budget overrides its default. `SET hash_partition_bytes`
does not re-derive either budget; `RESET` restores each registered startup default.

The per-GPU dynamic-filter Bloom budget is always **4× the query's
`scan_task_batch_size`**, including YAML scan-size overrides and internal test
settings. Multiplication saturates at the maximum unsigned 64-bit byte count.
The budget is engine-owned: `max_dynamic_filter_bloom_bytes_per_gpu` is no longer
accepted in YAML or registered as a SQL setting. Remove the old key from existing
configs. Use `enable_dynamic_filter_multi_partition: false` to disable accumulation.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `scan_task_batch_size` | Shared physical/effective GPU batch default described above | Target batch size for DuckDB scan tasks; must be greater than zero |
| `enable_compressed_materialization` | true | Store eligible integer and fixed-point DECIMAL values in value-preserving narrower carriers when exact pin-time bounds permit it; restore native carriers at type-sensitive boundaries. |
| `enable_dictionary_carrier` | false | Keep VARCHAR columns the source stores as a dictionary (a Simpatico pin, a dictionary-encoded Parquet column, a low-cardinality DuckDB table column) as DICTIONARY32 carriers past the scan, so grouped aggregates group on the codes. Independent of `enable_compressed_materialization`. |
| `max_sort_partition_bytes` | 0 (auto) | Max bytes per sort partition; when set, it alone decides the number of sort partitions. Auto: see `max_sort_partition_memory_fraction` and `sort_partition_auto_sizing`. |
| `hash_partition_bytes` | Shared physical/effective GPU batch default described above | Target partition size for hash joins and group-bys, and the largest output batch a hash join gathers. An INNER or LEFT hash join task produces at most the larger of this and 256 MiB of output, and leaves the rest of its probe batch to further tasks. Must be greater than zero |
| `concat_batch_bytes` | Shared physical/effective GPU batch default described above | Target output batch size for CONCAT and REPLICATE (`EXCEPT ALL` / `INTERSECT ALL`). REPLICATE may exceed the byte target by one row. A small value splits REPLICATE output into many small batches and slows those queries. 0 disables ordinary CONCAT coalescing and REPLICATE's byte target; CONCAT's `concat_all` mode still combines the whole partition. It is also how much input a hash PARTITION takes per task, up to 2 GiB and, for batches on a GPU, up to an eighth of that GPU's memory limit: its waiting input batches up to this size are hashed in one task and leave one batch per partition. 0 keeps one input batch per task |
| `cross_join_task_bytes` | Shared physical/effective GPU batch default described above | Target output size of each cross product task; a larger pair of input batches is split into tasks over row ranges of the left batch |
| `sort_sample_bytes` | 0 (all input) | Bytes of sorted input seen before computing sort partition boundaries. 0 waits for all the input. In a distributed plan, a sort whose rows are exchanged between workers and that is left at 0 takes one `scan_task_batch_size`; a sort that stays on worker 0 still waits for all its input |
| `max_build_hash_table_bytes` | 8× startup-resolved `hash_partition_bytes` | Max per-GPU estimated BUILD_PROBE hash-table bytes (measured build rows x 16 B; unavailable row counts decline admission). 0 disables BUILD_PROBE. |
| `max_build_probe_resident_bytes` | 8× batch default | Max per-GPU decoded folded build-side payload a BUILD_PROBE join may keep GPU-resident (un-spillable) for the whole probe stream. 0 disables BUILD_PROBE. |
| `max_broadcast_join_size` | 256 MiB | Max build-side size eligible for a broadcast join. A build below this size is replicated to every GPU (instead of hash-partitioned) when it is tiny, or when the DuckDB-estimated probe-to-build row ratio is at least `num_gpus * 1.25`. |
| `max_sort_partition_memory_fraction` | 0.33 | Fraction of GPU memory per sort partition when `max_sort_partition_bytes` is 0. With `sort_partition_auto_sizing` it is a fraction of the GPU's memory limit. Without it, and for the sort under a framed `WINDOW`, it is a fraction of the GPU memory free when the partition boundaries are chosen. |
| `sort_partition_auto_sizing` | true | For a query `ORDER BY`, derive the number of sort partitions from the GPU's memory limit, the merge route (`sort_merge_mode`) and the number of GPUs, so that it does not move with the memory in use. A sort whose data and sorted copy do not fit the GPUs gets partitions of a tenth of the limit. `false`: the data size over `max_sort_partition_memory_fraction` of the GPU memory free at that moment. See [SORT_SAMPLE](operators.md#sirius_physical_sort_sample--sort_sample). |
| `sort_key_encoding` | true | Order string sort keys and sort keys of several columns in the local sort of `ORDER BY` by radix sorts over a fixed-width encoding of the keys instead of cuDF's comparison sort. Both give a valid order; the encoded one is stable. `false` is for A/B comparison. [ORDER_BY](operators.md#sirius_physical_order--order_by) lists the key shapes left to cuDF. |
| `sort_coalesce_runs` | true | Sort groups of input batches as one run each in a query `ORDER BY`, so each sort partition receives few large sorted runs instead of one per input batch. |
| `sort_coalesce_memory_fraction` | 0.25 | Share of the smallest GPU's memory limit that the inputs of the local sorts running at once on one GPU may add up to; greater than 0 and at most 1. One coalesced run is at most this share divided by `sort_coalesce_concurrent_runs`. |
| `sort_coalesce_concurrent_runs` | 2 | Full runs one GPU sorts at the same time; a GPU starts another sort only within `sort_coalesce_memory_fraction`. `0`: a run is that share divided by `executor.pipeline.num_threads`, with no bound on the sorts running at once. |
| `sort_input_backpressure` | true | Schedule a coalescing local sort and the range partitioning of a query `ORDER BY` ahead of the pipeline producing their input, and give that pipeline no further task while input of twice `sort_coalesce_memory_fraction` of every GPU waits: unsorted for the local sort, sorted for the range partitioning. `false`: plan order, and no producer is held back. See [Input backlog](task-creator.md#input-backlog). |
| `sort_coalesce_string_keys` | true | Coalesce runs also when a sort key is a string. Applies only while `sort_key_encoding` is on: cuDF's comparison sort of string keys gets slower per row as a run grows. |
| `sort_merge_mode` | `auto` | Merge path of MERGE_SORT: `auto`, `windowed` or `one_shot`. See [Sort Merge](#sort-merge). |
| `sort_merge_window_rows` | 0 (derive) | Maximum rows per input window of the windowed merge; 0 or at least 1024 |
| `sort_merge_output_bytes` | 0 (derive) | Output chunk target per windowed merge task; 0 or at least 1 MiB; accepts byte suffixes |
| `sort_merge_one_shot_max_fraction` | 0 (derive) | In `auto` mode, the fraction of GPU memory above which a partition takes the windowed path; 0 or in (0, 1] |
| `sort_merge_max_fan_in` | 8 | Most sorted runs one merge task reads; at least 2 |
| `sort_merge_disabled_rules` | 64 | Bit set of merge sizing and planning rules to switch off. See [Sort Merge](#sort-merge). |
| `mark_join_build_switch_ratio` | 8.0 | For STANDARD MARK joins, build on the smaller (left) side when `right_rows >= ratio * left_rows` (0 disables) |
| `enable_dynamic_filter` | true | Enable runtime filters for eligible hash joins. Plan-time wiring admits keys by join type (not join mode); at delivery, any join whose build side arrives as one whole batch publishes — a single-partition or broadcast `BUILD_PROBE` build, and a single-partition `STANDARD`/`MIXED_JOIN` build on the same terms. Targets may be probe scans or join-edge endpoints. An eligible build selects a raw exact IN-list for 1–12 supported build rows, otherwise a hash IN-list within the L2 budget or a Bloom. |
| `enable_dynamic_zone_map_filter` | false | Publish build-key min/max filters in addition to membership filters. Parquet scans use them for row-group pruning; duckdb-native scans apply them post-decode. Requires `enable_dynamic_filter`; intended for clustered-keyset workloads. |
| `enable_dynamic_filter_row_group_pruning` | true | Give a whole-build membership filter on a signed integer or `DATE` key its smallest and largest key when a plain Parquet scan consumes it. The scan skips the row groups whose footer statistics lie outside that range before reading them; no row filter is added to the reader. Does not affect zone-map pruning. Requires `enable_dynamic_filter`. |
| `dynamic_filter_domain_coverage_threshold` | 0.9 | Positive finite threshold. Before constructing filters or accumulated partials, skip an eligible key when the complete build covers at least this fraction of its unfiltered row domain. Native scans use catalog bounds and genuine uniqueness proofs; matching materialized Parquet pins may supply exact row counts and per-column `unique_cols` usefulness hints. Unknown/zero domains and builds exceeding the domain disable the gate. Values above 1.0 disable it; exactly 1.0 fires only at full coverage. `0.45` is an explicit measurement profile, not the production default. |
| `dynamic_filter_inlist_max_l2_fraction` | 0.125 | Finite threshold in [0, 1]: maximum estimated cuco-set size for the exact hash IN-list, as a fraction of the smallest probe-GPU L2. Larger sets use Bloom when supported. For keys not handled by the raw IN-list, 0 selects Bloom when supported, while 1.0 reproduces the legacy L2-fit rule only when L2 size is known. If L2 size is unknown, the hash IN-list is ineligible and selection falls back to Bloom or no membership filter. The 0.125 default comes from a GB300 residency sweep: hash-set probe cost is flat below ~0.28 of L2 and degrades beyond it, while Bloom was at least 2.2x faster at every swept set size. |
| `enable_runtime_distinct_build_probe` | false | Internal: not accepted in YAML, and settable with `SET` only when `SIRIUS_ENABLE_TEST_OPTIONS=1`; see the note below. For `BUILD_PROBE` INNER/LEFT equality joins whose build-key uniqueness the planner could not prove, test distinctness at runtime (one `cudf::distinct_count` pass over the cached build, dimension-scale builds only) and take the single-pass `cudf::distinct_hash_join` instead of the general two-pass join when the keys are distinct. |
| `use_hw_decompression` | false | Startup-only opt-in to cuDF hardware (on-GPU) decompression for compressed Parquet scans. When set and every GPU reports support, Sirius exports `LIBCUDF_HW_DECOMPRESSION=ON` for the lifetime of the context. Enable only on GPUs known to support it: the support probe is also true on some GPUs (e.g. T4) where the runtime path fails. |
| `enable_dense_count_join` | true | Fuse `COUNT(col \| *) GROUP BY <preserved-side join key>` over a LEFT/RIGHT integer equi-join into the `DENSE_COUNT_JOIN` operator (TPC-H q13 shape): a direct-address count histogram over the preserved key domain replaces the join build, output materialization, and re-aggregation. |
| `enable_delim_aggregate_reuse` | true | Compute a decorrelated subquery's MIN/MAX/AVG from the delim CTE's outer rows instead of rescanning the subquery's tables, when the outer rows provably hold every subquery row for their key (TPC-H q2 and q17 shapes). See [Subquery Aggregates from the Delim CTE's Rows](optimizations.md#subquery-aggregates-from-the-delim-ctes-rows). |
| `enable_equal_join_sharing` | true | Compute two inner joins that hold the same rows under one operator once, as a materialized CTE read in both places (TPC-H q11 shape), when one of them outputs every column of the other. See [Equal Joins Computed Once](optimizations.md#equal-joins-computed-once). |
| `enable_subquery_aggregate_reuse` | true | Take the outer query's per-key aggregates from an `IN` subquery that already computed them over the same rows, instead of scanning and aggregating those rows again (TPC-H Q18 shape). See [Subquery Aggregate Reuse](optimizations.md#subquery-aggregate-reuse). |
| `enable_partial_aggregate_below_join` | true | Compute `SUM`/`MIN`/`MAX` per join key below a join whose other side only adds variable-width columns the aggregate groups by, and combine the partial results above it (TPC-H q10 shape). The join is an inner join, or an outer join that keeps every row of the aggregated side. See [Partial Aggregate Below a Payload Join](optimizations.md#partial-aggregate-below-a-payload-join). |
| `enable_subquery_key_carry` | true | Restrict every table a correlated subquery ties to its correlation column by an equality to the outer rows' keys, before DuckDB orders the joins (TPC-Havoc Q05 shape). See [Subquery Keys Carried Across an Equality](optimizations.md#subquery-keys-carried-across-an-equality). |
| `enable_exists_from_aggregate` | true | Drop a correlated `EXISTS` whose rows a scalar aggregate subquery of the same query also reads, and keep the outer rows that have a group. See [EXISTS Answered from an Aggregate Subquery](optimizations.md#exists-answered-from-an-aggregate-subquery). |
| `enable_narrowing_expression_pushdown` | true | Compute a projection's DECIMAL or DOUBLE `+`, `-`, `*` expression below the inner join under it when its inputs come from one join side, are used nowhere else, and are wider than the result (TPC-H q9's `amount`). A DECIMAL operation moves only when it cannot overflow. When both row counts are available, the estimated join output must be more than 20% of that side's estimated rows to limit extra arithmetic; exactly 20% is DuckDB's default filter estimate. |
| `enable_late_dimension_join` | false | Experimental. Join a small unfiltered lookup table after the aggregation instead of below the joins when its columns are only GROUP BY keys (TPC-H q9's `nation`). Only one-argument `sum`, `min` and `max` qualify. A `sum` over a 128-bit input moves only when the input is a DECIMAL of at most 19 digits, whose subtotals stay below 10^38; a wider DECIMAL or a HUGEINT keeps the join. For a floating-point `sum`, a grouped lookup column must be the join key, a PRIMARY KEY or a top-level physical Parquet column the planner proves distinct and non-NULL in the current files (at most 64 files and 100,000 rows, with default Parquet reader options including INT96 and UTF-8 decoding). On a distributed worker, any pin of some of those files that holds the column declines the proof, because a worker can serve its shard from it. Every pin of those files holding the column must also prove it unique with `pin_table_prove_unique_keys` enabled. This includes partial pins because adding missing columns can retain the pinned values. The join moves only when the lookup columns the rows would stop carrying reach one GPU's downgrade threshold, so small data keeps its plan. |
| `dense_count_join_max_bytes` | 0 (auto) | Internal: not accepted in YAML, and settable with `SET` only when `SIRIUS_ENABLE_TEST_OPTIONS=1`. Cap on `DENSE_COUNT_JOIN`'s combined direct-address histogram footprint; a key domain too wide for the budget takes the operator's exact sparse (eager-aggregation) strategy. Auto = 10% of the smallest GPU memory space, or 2 GiB when that capacity is unknown. |
| `stream_right_joins` | true | Size a RIGHT hash join from its build side, so a build that fits in memory runs BUILD_PROBE and streams the probe through the kept hash table instead of pairing build and probe batches. A COUNT directly above such a join that groups on the build key alone is then computed inside the join (TPC-H Q13). |
| `pin_table_prove_unique_keys` | true | Prove pinned parquet columns distinct at pin time (every integer and string column is observed, and every column of a table under one million rows) and let a join whose build key was proven distinct take the single-pass distinct hash join, as for a PRIMARY KEY. `false` makes the planner ignore pin-time facts and disables the probe, so late materialization also gets no group-by-rowid ride or rider. |
| `pin_table_unique_exact_max_bytes` | 0 (auto) | Cap on the values a pin retains, across all columns together, for the pin-time exact uniqueness check, which sorts a whole column when its chunks overlap in range. Each retained chunk holds a GPU reservation, and integer columns, then earlier columns, take priority when the cap, free GPU memory or a reservation is short; the check's peak GPU use is about three times the cap. A column that no longer fits stays unproven. `0` uses 10% of the capacity of the GPU memory space the pin runs on. |
| `parquet_footer_statistics_max_remote_reads` | 1024 | The most footers of remote files (`s3://`) the footer-statistics pass reads for one Parquet scan while planning. A scan that needs more is planned without footer statistics and without a footer row count; none of its footers is read. Only files whose statistics are not cached for their current version count. `-1`: no limit. `0`: cached statistics only. The SQL setting of the same name overrides it for a connection. |
| `parquet_footer_statistics_max_local_reads` | 16384 | The same limit for local files. |
| `iceberg_equality_key_bounds_max_bytes` | 256 MiB | Host bytes of Iceberg equality-delete key bounds one scan's plan keeps, of delete and data files together. A plan that would keep more keeps none and takes no delete file off a list. `0` turns the pruning off. See [Equality deletes](scan.md#equality-deletes). |
| `iceberg_equality_key_bounds_max_comparisons` | 4194304 | Times one plan compares the bounds of a key between an equality-delete file and a data file. Past it a delete file stays on the lists it was not compared for. `0` turns the pruning off. |
| `iceberg_equality_key_bound_max_length` | 64 | Longest key bound, in bytes, a plan keeps and compares; a longer one counts as not recorded. `0` turns the pruning off. |
| `iceberg_position_delete_max_files` | 16 | Maximum number of Iceberg position-delete files in a batch. DuckDB's thread count and open-file allowance can reduce the batch size. Set to `1` to read one file at a time. |
| `dynamic_filter_keep_threshold` | 0.9 | Finite threshold in [0, 1] for disabling post-decode filtering once a measured split keeps more than this fraction of its rows; 1.0 keeps filtering always on. |
| `enable_pinned_zone_map_pruning` | true | Capture per-chunk min/max statistics while pinning and use them to skip cached chunks that cannot match a scan filter. |
| `admission_bytes_per_gpu` | 0 (off) | Target projected input bytes per GPU. At admission the engine estimates the bytes a query's scans decode (their output columns, plus the columns read only to evaluate pushed-down filters) and its streaming sources receive, and takes the smallest GPU subset that keeps each GPU under this figure, bounded by `topology.gpus_per_query`. `0` disables the estimate, leaving the allocation to `topology.gpus_per_query` alone. The row count per scan is the larger of the planner's filtered estimate and the scan's unfiltered row count, because the planner's filter selectivity under-counts range and `LIKE` filters by several times and under-counting admits too few GPUs. The unfiltered count is the table's row count for a DuckDB table and the sum of the files' footer row counts for a Parquet scan the footer-statistics pass covered: `parquet_footer_statistics` on (its default), no more uncached footers than `parquet_footer_statistics_max_remote_reads` / `parquet_footer_statistics_max_local_reads` allow, and a file list DuckDB did not replace while optimizing. Any other Parquet scan takes DuckDB's own estimate of its unfiltered rows. A `STREAMING_SOURCE` (the input stream of a fragment) that is closed when the query is admitted is sized from the decoded bytes of the batches it holds, which is its real size; a fragment's inputs are always closed by then, since it runs only once they are. A stream still open at admission is sized from the row count its fragment declared (`Fragment::declare_input_cardinality`) and the widths of its declared columns. A query with an input that has no row count, such as an open stream that declared none or declared `0`, is not sized and keeps every GPU `topology.gpus_per_query` allows. The per-scan facts are collected at plan time only when the setting is non-zero and the query has more than one candidate GPU (or DEBUG logging is on), and not for a plan already left to DuckDB (`gpu_execution` off, or a CPU fallback), so a query planned with the setting at `0` costs nothing extra. On a single GPU the estimate decides nothing and is logged at DEBUG. |
| `avg_variable_column_bytes` | 32 | Per-row width assumed for variable-width columns (VARCHAR, LIST, STRUCT) when estimating input bytes and no source states a width. A fixed-size `ARRAY` is not charged this width: it costs a 4-byte list offset plus its length times the width of its element, as the native decoder budgets it, so `FLOAT[768]` is 3,076 bytes a row. A nested `ARRAY` element is sized the same way, and a variable-width element costs this width each. A top-level `VARCHAR` column of a Parquet scan that has a footer row count (see `admission_bytes_per_gpu`) uses the footers' unencoded byte-array sizes plus a 4-byte offset for the rows of the row groups that state them, and this width for the rows of the files and row groups that state none; encoded sizes are not used. A DuckDB table's string column takes the statistics' maximum string length plus the 4-byte offset. Fixed-width columns use their real carrier width. Admission reads this setting only when `admission_bytes_per_gpu` is non-zero. The planner reads it whatever that setting is, for every `RIGHT SEMI` and `RIGHT ANTI` join: it sizes the join's kept side with the same per-row widths, the `ARRAY` rule included, to decide whether that side fits `max_build_probe_resident_bytes` and the join can build on it. |
| `enable_runtime_size_estimation` | false | Size grouped-aggregation partitions from projected input, allowing a partial ingress barrier. |
| `enable_decimal_sum_stats_bound` | true | Decide at plan time, from base-table statistics, whether a DECIMAL32/DECIMAL64 SUM or AVG input, or the BIGINT input of a SUM or AVG that DuckDB accumulates in HUGEINT, must be widened before aggregation, or whether a DECIMAL128 SUM input can be summed as DECIMAL64. An input whose magnitude bound the planner can prove skips the per-batch min/max scan and its stream synchronization; unproven inputs are still measured per batch. |

**Note:** `admission_bytes_per_gpu` is a parallelism dial, not a memory budget. Peak GPU residency is bounded by partition sizing (`hash_partition_bytes` and the batch settings), not by the admitted GPU count — a query on fewer GPUs processes more partitions sequentially at roughly unchanged peak memory, trading wall-clock for freed devices. Tune it against how much of the fleet a query should occupy, not against VRAM.

`max_build_probe_resident_bytes` is connection-local: `SET` and `RESET` affect only the
issuing connection, and `SET GLOBAL` is rejected. Planning captures its value from the
immutable query options; existing plans retain their admission budget. `RESET` restores
the registered default (including a YAML override).

**Note:** `max_build_probe_resident_bytes` can be larger than `concat_batch_bytes`. When the partition operator selects BUILD_PROBE, or folds a single-partition build whole for dynamic-filter publication (both admissions bounded by `max_build_probe_resident_bytes`), it configures CONCAT to concatenate all build batches into one. Other joins (STANDARD, MIXED) still use `concat_batch_bytes` as the batch size threshold.

BUILD_PROBE admission requires measured build rows and a full-build count within `cudf::size_type`'s row limit, so even a completely skewed partition can be concatenated. MARK joins follow the same admission rules as SEMI joins and can use partitioned STANDARD execution. Hash-table costs exclude cuco capacity rounding and auxiliary allocations; hash-partitioned admissions use rounded-up averages that do not bound skew. Resident accounting uses decoded bytes even for compressed inputs. Folding can temporarily hold both input and output, and concurrent joins can exhaust available memory despite individual admission budgets.

Runtime distinct-build probing is an internal join policy, not a user configuration choice. It is
temporarily disabled while the cuCollections defect tracked in #1600 remains unresolved. The
engine retains the guarded single-pass `cudf::distinct_hash_join` path for policy-controlled use
after that dependency is fixed.

### Sort Merge

**Files:** `src/sirius_config.hpp`, `src/config/options/operator.hpp`, `src/sirius_extension.cpp`, `src/op/merge/merge_config.cpp`

Six settings control how MERGE_SORT merges the sorted runs of a partition (see
[Operators](operators.md#sirius_physical_merge_sort--merge_sort)). Each is a key under
`sirius.operator_params` and a session `SET` variable of the same name.

| Setting | Type | Default | Meaning |
|---------|------|---------|---------|
| `sort_merge_mode` | VARCHAR | `auto` | `auto`: windowed merge for a partition that has a batch off the GPU tier, that has 2^31 - 1 rows or more, whose bytes plus output exceed `sort_merge_one_shot_max_fraction` of the GPU, or whose one-shot merge does not fit the GPU beside the rest of the sort; otherwise one-shot. `windowed`: always the windowed k-way merge. `one_shot`: always the concat-then-merge path. Case-insensitive. |
| `sort_merge_window_rows` | UBIGINT | 0 | `n`: maximum rows per window of a run read through a window buffer. An explicit value also bounds the rows one merge round emits; a derived one does not (see `round rows` below). 0 derives it. |
| `sort_merge_output_bytes` | UBIGINT | 0 | Output chunk target per merge task. 0 derives it. The config file accepts byte suffixes. |
| `sort_merge_one_shot_max_fraction` | DOUBLE | 0 | The `auto` threshold, as a fraction of the device's total GPU memory. 0 derives it. |
| `sort_merge_max_fan_in` | UBIGINT | 8 | Most runs one merge task reads. A partition with more runs is merged in passes. |
| `sort_merge_disabled_rules` | UBIGINT | 64 | Bit set of the rules below to switch off; 0 puts all of them in force. Meant for measuring each rule. |

The rules of `sort_merge_disabled_rules` (`merge::merge_rule`); a set bit switches its rule off:

| Bit | Rule | Default |
|-----|------|---------|
| 1 | Pass plan: a short first merge, so every later merge and the final pass read `fan_in` runs | on |
| 2 | Budget floor: `G` is at least a quarter of the device's GPU memory | on |
| 4 | Budget per open partition: `T = clamp(partitions, 1, executor threads)`, also the open-partition cap | on |
| 8 | In-place reservation: no window buffers reserved for runs sliced in place, but one spare | on |
| 16 | Output-sized rounds: `round rows` below, and an output target of `B / 8` instead of `B / 16` | on |
| 32 | Row-count guard: in `auto` mode a partition of 2^31 - 1 rows or more is windowed | on |
| 64 | One-shot cold-start estimate of 2.5 × the input instead of 2 ×. It spares the first task an OOM retry, but slows a one-shot sort larger than the GPU. | off |
| 128 | In `auto` mode a partition whose only run is on the GPU is forwarded without a merge | on |
| 256 | STRING slot estimate from the STRING columns' own width | on |
| 512 | One-shot fit: in `auto` mode a partition under the threshold is still windowed when the one-shot merges that run at once do not fit the GPU together with the runs of the whole sort | on |

Partitions with nested columns or late materialization take the one-shot route in every mode, and
the sort under a framed `WINDOW` always merges one-shot, whatever `sort_merge_mode` says (see
[Operators](operators.md#sirius_physical_merge_sort--merge_sort)).

**Derivation.** A value left at 0 is derived for each partition when its first merge task is
created (`merge::derive_merge_config()`), from:

- `G`: GPU memory available on the device (free plus reserved by tasks in flight), at least a
  quarter of the device's total GPU memory;
- `T`: windowed partitions that can be open at once on the device: the partitions the operator
  has, at most `executor.pipeline.num_threads`;
- `w`: estimated row width in bytes (fixed widths, plus an equal share of the rest of the average
  row for each variable-width column);
- `k`: the fan-in, `min(runs in the partition, fan-in cap)`.

The per-task budget is `B = 0.5 × G / T`.

| Value | Heuristic |
|-------|-----------|
| Fan-in cap | `clamp(B / (3 × 65536 × w), 2, sort_merge_max_fan_in)`: the most runs whose windows fit `B` with `n` at its floor |
| `sort_merge_window_rows` | `n = min(max(B / (3 × k × w), 65536), G / (16 × k × w))`, at least 1. The ceiling is applied last, so it wins when it is below the 65,536-row floor. |
| `sort_merge_output_bytes` | `clamp(B / 8, 64 MiB, 1 GiB)` |
| round rows | `max(n, output target / w)`, at most 2^30 - 1: the most rows one round emits, and the rows a run sliced in place offers a round. Equal to `n` when `sort_merge_window_rows` is set. |
| `sort_merge_one_shot_max_fraction` | 0.20 below 16 GiB of total GPU memory, 0.25 below 64 GiB, otherwise 0.33 |

For a query `ORDER BY`, `wrap_order_by` gives MERGE_SORT a budget provider: `G` comes from the GPU
memory space that holds most of the partition's bytes (the smallest GPU space when no run is on a
GPU) and `T` is bounded by the configured `executor.pipeline.num_threads`. A MERGE_SORT without a
provider uses the default executor width, and a partition with no batch on the GPU reuses the last
GPU space the operator saw, or sizes for 8 GiB and logs a warning when it has seen none. The
derived values are logged at DEBUG level (`sort merge config: ...`).

**Validation.** `SET` throws an invalid-input error and keeps the previous value. A config file
with such a value is rejected, with the key named by its full path (see [Errors](#errors)).

| Setting | Accepted |
|---------|----------|
| `sort_merge_mode` | `auto`, `windowed`, `one_shot` |
| `sort_merge_window_rows` | 0, or at least 1024 (values above 2^31 - 1, the cuDF row limit, are treated as 2^31 - 1) |
| `sort_merge_output_bytes` | 0, or at least 1 MiB |
| `sort_merge_one_shot_max_fraction` | 0, or in (0, 1]; NaN and infinity are rejected |
| `sort_merge_max_fan_in` | at least 2 (values above 4096, the merge kernel's limit, are treated as 4096) |
| `sort_merge_disabled_rules` | 0 to 1023: a bit set of the ten rules above |

The variables are session settings: `SET GLOBAL` is rejected and `RESET` restores the config-file
value. After an OOM a windowed task may run with a smaller window and output target than these
values; see [Shrink Before Retry](memory-management.md#shrink-before-retry).

```sql
SET sort_merge_mode = 'one_shot';        -- concat-then-merge, for A/B comparison
SET sort_merge_mode = 'windowed';        -- force the windowed merge
SET sort_merge_window_rows = 1048576;    -- pin n
SET sort_merge_window_rows = 0;          -- back to the derived n
```

## Telemetry

```yaml
sirius:
  telemetry:
    enable_quent: true
    enable_nvtx: false
    output_directory: telemetry_data
    engine_name: siriusDB
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enable_quent` | bool | true; false in released extensions | Emit Quent telemetry as NDJSON files. When false, nothing is written. |
| `enable_nvtx` | bool | false | Capture NVTX ranges from Sirius and dependency images such as libcudf into Quent. No-op when `enable_quent` is false. |
| `output_directory` | non-empty string | `telemetry_data` | Directory for Quent telemetry files. |
| `engine_name` | non-empty string | `siriusDB` | Engine name reported in engine-level telemetry. |
| `nvtx_injection_lib` | string | empty | Optional NVTX injection-library override. Normally unnecessary: a loadable Sirius uses its own DSO, while a Sirius-enabled DuckDB executable resolves the initializer from itself. `NVTX_INJECTION64_PATH` takes precedence. Used only when `enable_nvtx` is true. |

Per-query labels are configured separately from YAML. They can be set with the
`sirius_set_query_label` SQL function or inline with the `query_label` named
parameter on `gpu_execution(...)`:

```sql
-- Applies to the next Sirius query, including transparent plain-SQL execution.
CALL sirius_set_query_label('tpch_q1_iter1');
SELECT *
FROM lineitem
WHERE l_orderkey < 100;

-- Inline label for an explicit gpu_execution call.
CALL gpu_execution(
  'SELECT * FROM lineitem WHERE l_orderkey < 100',
  query_label = 'tpch_q1_iter1'
);
```

`sirius_set_query_label` is consumed once by the next Sirius query. For explicit
`gpu_execution(...)`, an inline `query_label` parameter takes precedence over a
pending label set with `sirius_set_query_label`.

### Generating Query Telemetry

To generate telemetry from Sirius queries, update the Sirius config file used by
the query run and enable Quent export:

```yaml
sirius:
  telemetry:
    enable_quent: true
    output_directory: telemetry_data
    engine_name: siriusDB
```

Load that config through the normal config resolution path, usually by setting
`SIRIUS_CONFIG_FILE=/path/to/sirius.yaml`. Any Sirius query run with
`enable_quent: true` writes Quent ndjson files into `output_directory` as NDJSON.

For TPC-H Parquet runs, the helper script runs queries and labels each
`(query, iteration)` pair before executing it:

```bash
pixi run -- ./test/performance/run_tpch_parquet_and_generate_telemetry.sh \
  --iterations 1 \
  --parquet-dir /data/tpch/sf100/p16/zstd-8/ \
  100
```

Pass `--config <path>` to use a full Sirius config. If no query numbers are
provided, the script runs all 22 TPC-H queries.

Start the Quent analyzer server over the same telemetry directory to view the
captured telemetry:

```bash
pixi run quent
```

The `quent` Pixi task defaults to `telemetry_data`, and runs the telemetry
server with the UI enabled. If the config uses a different `output_directory`,
pass that path as the task argument:

```bash
pixi run quent /path/to/telemetry_data
```

Then open `http://localhost:8080` and select the captured Sirius engine/query.

## Thread Pool Configuration

Summary of the four executor thread pools. See [Executor Configuration](#executor-configuration)
and [Scan Manager & IO Configuration](#scan-manager--io-configuration) for the full YAML keys and
per-pool extras.

| Pool | YAML block | Default Threads | Thread Name Prefix | Purpose |
|------|-----------|----------------|-------------------|---------|
| `task_creator` | `executor.task_creator` | 4 (fixed) | `task_creator` | Task creation from scheduling requests |
| `gpu_pipeline_executor` | `executor.pipeline` | clamp(floor(3T/(8G)), 4, 8) per GPU | `gpu_pipeline` | GPU pipeline task execution |
| `downgrade_executor` | `executor.downgrade` | clamp(floor(T/(8G)), 1, 4) per executor | `downgrade` | Data tier migration (GPU→Host) |
| `scan_manager` | `executor.scan_manager` | 18 (fixed) | `scan_manager` | Scan metadata production (IO reactors are separate) |

Here T is the logical CPU hardware-thread count and G is the number of configured GPU memory
spaces, before any per-query GPU limit. Unknown CPU counts and zero configured GPUs use one.
Each expression is rounded down once and clamped independently. Pipeline and downgrade split
T/(2G) as 75% and 25% before applying their limits. HOST downgrade executors inherit the same
downgrade setting. These independently capped pools do not form a total CPU-thread budget.
Task creator and scan manager stay fixed at 4 and 18 threads, independent of T and G.

uring reactors default to 2 below 32 CPU hardware threads and 4 otherwise. REST reactors default
to clamp(floor(T/6), 8, 16) without kernel TLS (kTLS) and clamp(floor(T/6), 4, 16) with it. When
cuCascade's topology discovery reports kTLS loaded and the egress NIC's queue IRQs are steered to a
strict subset of its NUMA node's cores on fewer than 16 CPUs, the default is instead one reactor per
IRQ CPU (at least 4). Omitted or null YAML counts use these defaults; explicit counts take
precedence, including `rest_n_reactors: 0` for cuCascade's NIC-based automatic sizing. Resolution happens before deriving the pipeline-dependent REST and uring
readahead budgets and reserving reactor CPUs.

| CPU threads | GPUs | Pipeline / GPU | Task creator | Downgrade / executor | Scan manager | REST | uring |
|---|---|---|---|---|---|---|---|
| 20 | 1 | 7 | 4 | 2 | 18 | 8 | 2 |
| 32 | 1 | 8 | 4 | 4 | 18 | 8 | 4 |
| 96 | 4 | 8 | 4 | 3 | 18 | 16 | 4 |
| 192 | 8 | 8 | 4 | 3 | 18 | 16 | 4 |

The REST column is without kTLS. With kTLS loaded it is 4, 5, 16 and 16, unless the NIC's steered
IRQ CPUs (fewer than 16) set it to one reactor per IRQ CPU, at least 4.

The task-creator, downgrade, and scan-manager pools support optional CPU affinity lists
(`cpu_affinity`) for core pinning. GPU pipeline affinity is derived per executor from the selected
GPU's CPU topology, within the pipeline pool's `cpu_affinity` when one is set. When the REST
reactors pin to the NIC's IRQ CPUs, `scan_manager.reserve_rest_reactor_cpus` (on by default) takes
those CPUs out of all four pools. `num_threads` must be `> 0` for every pool.

## DuckDB SET Variables

Registered in `src/sirius_extension.cpp`. The `operator_params` setters, expression settings, and
pin-compression settings are connection-local overrides of the defaults registered for the database;
GLOBAL writes are rejected and RESET restores the registered default. Each execution uses one
immutable operator-options snapshot. Logging updates serialize runtime-wide. Hardware decompression
requires startup configuration.

### Logging

| Variable | Default | Description |
|----------|---------|-------------|
| `sirius_log_backend` | `spdlog`; `duckdb` in released extensions | Log sink: `spdlog`, `duckdb`, or `noop` |
| `sirius_log_level` | `info` | Log level: trace, debug, info, warn, error, critical, off (`spdlog` only) |
| `sirius_log_dir` | `log` | Log output directory (`spdlog` only) |
| `sirius_log_flush_seconds` | 3 | Log flush interval in seconds; 0 disables periodic flushing and negative values are rejected (`spdlog` only) |

- **`spdlog`** (default in source builds): writes the daily-rotated
  `<sirius_log_dir>/sirius_<date>.log`, honouring `sirius_log_level` and `sirius_log_flush_seconds`.
- **`duckdb`** (default in the released `sirius_cuda12`/`sirius_cuda13` extensions, which are
  built with `-DSIRIUS_DISTRIBUTION_DEFAULTS=ON`): routes logs into DuckDB's own logging under the `Sirius` log type; enable and
  read them with `CALL enable_logging(); SELECT * FROM duckdb_logs WHERE type = 'Sirius';`.
  Level and enable are governed by DuckDB, not `sirius_log_level`.
- **`noop`**: discards all logs.

Each statement's SQL text is logged at `info` when it begins. `CREATE SECRET` and `ATTACH` are the
exception, also when `EXPLAIN` wraps them: their literals are credentials, so the log names the
statement kind and withholds the text.
The statement is classified with DuckDB's tokenizer.

Messages from the embedded cuCascade library (GPU peer-access setup, topology discovery, CUDA
error reports, and its I/O layer) go to the same sink, prefixed `[cucascade]`.
cuCascade's own gate mirrors what the active sink accepts: `sirius_log_level` under `spdlog`,
nothing under `noop`, and under `duckdb` every record is handed to DuckDB, which applies its own
level exactly as it does to Sirius's records.

These can also be set at load via the `SIRIUS_LOG_BACKEND`, `SIRIUS_LOG_DIR`, and
`SIRIUS_LOG_LEVEL` environment variables.

The embedded FFI engine reads these variables when it constructs a `sirius::ffi::Context`.
If none is set, it leaves the current log sink unchanged. In source builds, if only
`SIRIUS_LOG_LEVEL` is set, the default `spdlog` backend writes to `./log/sirius_<date>.log`; if
only `SIRIUS_LOG_DIR` is set, the default `spdlog` backend writes there. Libraries built with
`SIRIUS_DISTRIBUTION_DEFAULTS` default to `duckdb`, so they need `SIRIUS_LOG_BACKEND=spdlog` for
file logs. An unknown backend leaves the current sink in
place. With `spdlog`, an unknown level falls back to `info` and emits a warning. The `duckdb`
backend needs a DuckDB database when the sink is installed, so selecting it in the FFI path
does not create a sink; this path has no SQL or settings entry point to enable or read DuckDB
logging. If the selected sink cannot be constructed, such as when the log directory is not
writable, context construction throws and restores the previous `Config::LOG_*` values while
leaving the previous sink active.

### Expression Evaluation

**File:** `src/expression_evaluator/expression_evaluator_strategy.hpp`

| Variable | Default | Description |
|----------|---------|-------------|
| `expression_evaluator_strategy` | `ast_interpret` | Expression evaluator strategy: `materialize`, `ast_interpret`, `ast_jit`, or `nvrtc_jit` (compiles each expression tree into one fused CUDA kernel with NVRTC; see [expression-executor.md](expression-executor.md)) |
| `enable_regex_jit_impl` | true | Enable the specialized JIT implementation for supported regex patterns |
| `nvrtc_jit_fuse_multiply_add` | false | Let `nvrtc_jit` kernels fuse a DOUBLE or FLOAT multiplication with an addition or subtraction of its product. Multiply-add chains run faster. The product is no longer rounded before the addition, so the sum can differ from DuckDB and from the other strategies, and where its terms cancel so can its sign, whether it is zero, and whatever is computed from it: comparisons and filter results, CASE branches, casts, join and group keys (see [expression-executor.md](expression-executor.md#setting-the-strategy)). Ignored by the other strategies |

These settings are connection-local: use `SET` or `SET SESSION`; `SET GLOBAL` is
rejected. `RESET` restores the registered default. Query initialization captures these
settings in an immutable snapshot, so later changes do not affect an existing query.
Evaluators retain their own policy values rather than reading mutable global defaults.

### Scan

| Variable | Default | Description |
|----------|---------|-------------|
| `enable_compressed_materialization` | true | Keep eligible integer and fixed-point DECIMAL values in narrower physical carriers until a native semantic boundary. |
| `enable_dictionary_carrier` | false | Keep dictionary-stored VARCHAR columns (Simpatico pins, Parquet, DuckDB tables) as DICTIONARY32 (keys plus codes) until a grouped aggregate or another native boundary. A batch whose dictionary keys exceed 512 KiB carries strings instead. |
| `parquet_footer_statistics` | true | Give DuckDB's optimizer the merged footer statistics of every file of an eligible multi-file Parquet scan; a scan over one of the two read limits below is planned without them. |
| `parquet_footer_statistics_max_remote_reads` | NULL | The most footers of remote files the pass reads for one scan: `-1` no limit, `0` cached statistics only. `NULL` takes `sirius.operator_params.parquet_footer_statistics_max_remote_reads`. |
| `parquet_footer_statistics_max_local_reads` | NULL | The same for local files; `NULL` takes `sirius.operator_params.parquet_footer_statistics_max_local_reads`. |

DuckDB reads column statistics for a scan of several Parquet files only with `union_by_name`.
Without them its optimizer estimates every scan filter at a fixed 20%, even an `IS NOT NULL` on a
column without NULLs, which can pick the wrong join order and build side. With
`parquet_footer_statistics` on, the pre-optimizer hook merges the footers' null counts and numeric,
date and decimal bounds and hands them to DuckDB through the scan's `column_statistics` option.
DuckDB then also uses them to prove filters always true or always false, as it does for one file.
Each file's statistics are read once per process for each set of Parquet reader options (options
such as `can_have_nan` change the bounds a footer reads as). They are reused while a local file's
size, inode and modification time are unchanged, but never while that time is less than 10 seconds
old (the rule DuckDB's own file caches use), and while an S3 object's size and strong ETag are
unchanged; an object without a strong ETag counts as a miss on each eligible scan. The glob's
listing supplies these, so checking costs no request; a local file listed without them (an explicit
file list) costs one `stat`. A scan's merged statistics are kept with the ids of the per-file
statistics they were made from and reused while the cache still answers every file with those
statistics, one entry per set of paths a scan is given (at most 128), so a glob that gains files
replaces its entry; footers that must be read are read in parallel on DuckDB's worker threads.
Scans with `union_by_name`, explicit `column_statistics` or a `schema` are left alone. At TPC-H
SF1000 this makes the `delim_join_as_cte = true` plan of Q21 build its `NOT EXISTS` anti join on
the small side (1.34 s to 0.50 s).

The footers are read when a query scans files whose statistics are not cached, unless they were
read ahead or a read limit skips the scan:
`pin_table` reads the footers of the Parquet files it pins, and `sirius_analyze_parquet` reads
those of any path or glob, including `s3://` globs, returning the number of files read (an error when nothing matches).
Reading ahead moves the cost, about 0.2 s for the 60 `lineitem` files at SF1000, from the first
query to table loading. Footers read ahead use DuckDB's default Parquet options, so only scans
with those options reuse them; other reader options need their own records, subject to admission.

Reading the footers costs planning time in proportion to the number of files, and remote footer
work can require network requests. The two read limits bound it: by default one scan reads at most
1,024 remote and 16,384 local footers. Before reading, the pass counts the footers a scan needs
that are not cached for the file's current version, remote and local files apart. If either count
is over its limit the scan is planned as DuckDB bound it: no footer is read and the scan gets
neither statistics nor a footer row count. For local files the count stops at the first miss that
exceeds the local limit: the admission pass does not check the remaining files of such a scan. It
is all or nothing because the statistics of some files are not statistics of the scan. A remote
file named in an explicit list, which the listing did not describe, counts as a read even when
cached, since checking it takes a request. Explicit analysis and pin-time footer warming are exempt
from the two limits. An eligible later scan can reuse warmed records in the same process when its
reader options and the files' validated versions match. The two SQL settings are per connection;
`SET GLOBAL` and `RESET GLOBAL` are refused, and the engine-wide values come from the YAML.

The statistics of every file read stay cached, for each set of reader options, so the cache grows
with the number of distinct files scanned. The per-file cache has no capacity limit. A bounded
cache could turn a previously warmed file into a miss; that miss counts toward admission, and an
admitted scan may need to read the footer again. A read limit bounds misses, not the total scan
size. A scan's footer row count belongs to the plan whose planning covered the scan, and to the
copies Sirius makes of that plan; another statement over the same paths does not supply it. It is
unknown when `parquet_footer_statistics` is off, when a limit is exceeded, when a footer cannot be
read, and when DuckDB replaces the scan's file list while optimizing, as partition pruning does. A
collected count is kept, without a capacity limit, while the plan or a Sirius copy holding the
scan's file list exists; it is also missing when DuckDB copies a scan while optimizing. Entries of
file lists that are gone are dropped lazily.

```sql
SELECT files FROM sirius_analyze_parquet('/data/tpch_sf1000/lineitem/*.parquet');
```

The scan-task batch target is derived from effective GPU capacity. Advanced
benchmark and test envelopes may still override `scan_task_batch_size` in YAML
under `sirius.operator_params`, where it must remain greater than zero, but it
is not a normal session setting.

`enable_compressed_materialization` is also accepted in YAML under `sirius.operator_params`.
At pin time, exact per-chunk bounds select stored carriers. At query planning, a matching pinned
entry's recorded column-storage metadata determines the scan carriers; Parquet footer and DuckDB
catalog statistics are not consulted for this decision. Unpinned scans stay native, and exact
runtime bounds guard any narrowing cast required after a plan becomes stale. Changing the setting
does not rewrite an existing pinned entry; cached scans normalize its stored carriers for the
current query. See [Compressed Materialization](compressed-materialization.md) for eligibility,
restoration boundaries, and cache-reservation behavior.

```sql
SET enable_compressed_materialization = false;
```

`enable_dictionary_carrier` (also accepted under `sirius.operator_params`) extends this to strings.
A VARCHAR column the scan does not filter on qualifies when its source stores it as a dictionary:
- its GPU- or host-tier pin uses a Simpatico `dictionary` plan;
- it is a Parquet column whose every chunk in the first file is dictionary-encoded with a dictionary
  of at most 256 KB. Before libcudf 27.02, the scan must also have no table filters, and every other
  projected string column must be dictionary-encoded too (cuDF returns all flat string columns as
  dictionaries or none);
- it is a DuckDB table column whose distinct-count estimate is at most 65,536 and whose distinct
  values at their longest length fit the 512 KiB carrier cap.

The scan then returns the keys and INT32 codes instead of the strings,
and a grouped aggregate groups on the codes; anything else that reads the column decodes it first.
See [Optimizations](optimizations.md#dictionary-carrier) for measurements.

```sql
SET enable_dictionary_carrier = true;
```

### Pipeline / Operator

The Iceberg equality-delete key-bound limits and position-delete limits under
[Operator Parameters](#operator-parameters) also accept connection-level `SET` overrides
using the same names. Both position-delete limits must be positive integers.

| Variable | Default | Description |
|----------|---------|-------------|
| `max_sort_partition_bytes` | 0 (auto) | Max sort partition bytes |
| `max_sort_partition_memory_fraction` | 0.33 | Auto sort-partition fraction when `max_sort_partition_bytes` is 0: of the GPU's memory limit with `sort_partition_auto_sizing`, of the free GPU memory without it |
| `sort_merge_mode` | `auto` | MERGE_SORT merge path: `auto`, `windowed` or `one_shot`; see [Sort Merge](#sort-merge) |
| `sort_merge_window_rows` | 0 (derive) | Maximum rows per input window of the windowed merge; 0 or at least 1024 |
| `sort_merge_output_bytes` | 0 (derive) | Output chunk target per merge task, in bytes; 0 or at least 1 MiB |
| `sort_merge_one_shot_max_fraction` | 0 (derive) | Fraction of GPU memory above which `auto` takes the windowed path; 0 or in (0, 1] |
| `sort_merge_max_fan_in` | 8 | Most sorted runs one merge task reads; at least 2 |
| `sort_merge_disabled_rules` | 64 | Bit set of merge sizing and planning rules to switch off; see [Sort Merge](#sort-merge) |
| `hash_partition_bytes` | Shared physical/effective GPU batch default | Hash partition target size; must be greater than zero |
| `sort_sample_bytes` | 0 (all input) | Bytes of sorted input seen before computing sort boundaries. In a distributed plan, 0 means one `scan_task_batch_size` for a sort whose rows are exchanged between workers |
| `sort_partition_auto_sizing` | true | Derive the number of sort partitions of a query `ORDER BY` from the GPU's memory limit and the merge route; `false`: from the GPU memory free when the boundaries are chosen |
| `sort_key_encoding` | true | Radix-sort string and multi-column sort keys through a fixed-width encoding in the local sort of `ORDER BY`; `false` uses cuDF's comparison sort |
| `sort_coalesce_runs` | true | Sort groups of input batches as one run each in a query `ORDER BY` |
| `sort_coalesce_memory_fraction` | 0.25 | Share of a GPU's memory limit for the inputs of the local sorts running at once; in (0, 1] |
| `sort_coalesce_concurrent_runs` | 2 | Full runs one GPU sorts at the same time; 0 means one per GPU executor thread, with no bound on the sorts running at once |
| `sort_input_backpressure` | true | Run a coalescing local sort and the range partitioning ahead of the pipeline producing their input, and hold that pipeline back while input waits |
| `sort_coalesce_string_keys` | true | Coalesce runs also when a sort key is a string; applies only while `sort_key_encoding` is on |
| `max_build_hash_table_bytes` | 8× startup-resolved `hash_partition_bytes` | Max per-GPU estimated BUILD_PROBE hash-table bytes (measured build rows × 16 B) |
| `max_build_probe_resident_bytes` | 8× batch default | Max per-GPU decoded folded build payload kept GPU-resident by a BUILD_PROBE join |
| `max_broadcast_join_size` | 256 MiB | Max build-side size eligible for a broadcast join |
| `mark_join_build_switch_ratio` | 8.0 | STANDARD MARK join build-side switch ratio (0 disables) |
| `enable_dense_count_join` | true | Enable the fused count-over-outer-join operator; accepted only as a strict boolean under `sirius.operator_params`. |
| `enable_delim_aggregate_reuse` | true | Compute decorrelated subquery aggregates from the delim CTE's outer rows |
| `enable_equal_join_sharing` | true | Compute two equal inner joins under one operator once, as a materialized CTE; see [Optimizations](optimizations.md#equal-joins-computed-once). Test-only as a `SET` variable: it exists only when the process starts with `SIRIUS_ENABLE_TEST_OPTIONS=1`. Otherwise set `sirius.operator_params.enable_equal_join_sharing` in YAML. |
| `enable_subquery_aggregate_reuse` | true | Reuse an `IN` subquery's per-key aggregates instead of scanning its rows again. See [Subquery Aggregate Reuse](optimizations.md#subquery-aggregate-reuse). Set it in YAML under `sirius.operator_params`, or use `SET` with `SIRIUS_ENABLE_TEST_OPTIONS=1`. |
| `enable_exists_minmax_rewrite` | true | Rewrite sibling correlated `[NOT] EXISTS` with one `=` and one `<>` correlation over the same table into one scan and a per-key `MIN`/`MAX` aggregate; see [Optimizations](optimizations.md#correlated-exists-minmax-rewrite). |
| `enable_partial_aggregate_below_join` | true | Aggregate below a join that only adds group-by payload: an inner join, or an outer join that keeps every row of the aggregated side; see [Optimizations](optimizations.md#partial-aggregate-below-a-payload-join). Test-only as a `SET` variable: it exists only when the process starts with `SIRIUS_ENABLE_TEST_OPTIONS=1`. Otherwise set `sirius.operator_params.enable_partial_aggregate_below_join` in YAML. |
| `partial_aggregate_min_kept_share` | 0.7 | The share of its unfiltered rows a scan joined to the aggregated input must be estimated to keep for the partial aggregate pushdown to apply; 0 accepts any other side. Test-only: it exists only when the process starts with `SIRIUS_ENABLE_TEST_OPTIONS=1`, and has no YAML key. |
| `partial_aggregate_max_extra_keys` | 1 | The columns the pushed aggregate may group by beyond the join's keys. Test-only: it exists only when the process starts with `SIRIUS_ENABLE_TEST_OPTIONS=1`, and has no YAML key. |
| `partial_aggregate_min_rows_per_key` | 8 | The rows each group of the pushed aggregate must be estimated to combine, at least, for the partial aggregate pushdown to apply where the query does not group by the aggregate's keys; 0 leaves the statistics out, so only the grouping decides. Test-only: it exists only when the process starts with `SIRIUS_ENABLE_TEST_OPTIONS=1`, and has no YAML key. |
| `enable_subquery_key_carry` | true | Restrict every table a subquery ties to its correlation column by an equality to the outer rows' keys, before DuckDB orders the joins; see [Optimizations](optimizations.md#subquery-keys-carried-across-an-equality). Test-only as a `SET` variable: it exists only when the process starts with `SIRIUS_ENABLE_TEST_OPTIONS=1`. Otherwise set `sirius.operator_params.enable_subquery_key_carry` in YAML. |
| `enable_exists_from_aggregate` | true | Drop a correlated `EXISTS` whose rows a scalar aggregate subquery of the same query also reads, and keep the outer rows that have a group; see [Optimizations](optimizations.md#exists-answered-from-an-aggregate-subquery). Test-only as a `SET` variable: it exists only when the process starts with `SIRIUS_ENABLE_TEST_OPTIONS=1`. Otherwise set `sirius.operator_params.enable_exists_from_aggregate` in YAML. |
| `stream_right_joins` | true | Size a RIGHT hash join from its build side, so a build that fits in memory runs BUILD_PROBE and streams the probe through the kept hash table instead of pairing build and probe batches. A COUNT directly above such a join that groups on the build key alone is then computed inside the join (TPC-H Q13). Test-only as a `SET` variable: it exists only when the process starts with `SIRIUS_ENABLE_TEST_OPTIONS=1`. Otherwise set `sirius.operator_params.stream_right_joins` in YAML. |
| `enable_narrowing_expression_pushdown` | true | Compute a projection's DECIMAL or DOUBLE `+`, `-`, `*` expression below the inner join under it when its inputs come from one join side, are used nowhere else, and are wider than the result (TPC-H q9's `amount`). A DECIMAL operation moves only when it cannot overflow, by its types or by DuckDB's statistics of its inputs: below the join it also runs on the rows the join drops. When both row counts are available, the estimated join output must be more than 20% of that side's estimated rows to limit extra arithmetic; exactly 20% is DuckDB's default filter estimate. Test-only as a `SET` variable: it exists only when the process starts with `SIRIUS_ENABLE_TEST_OPTIONS=1`. Otherwise set `sirius.operator_params.enable_narrowing_expression_pushdown` in YAML. |
| `enable_late_dimension_join` | false | Experimental. Join a small unfiltered lookup table after the aggregation instead of below the joins when its columns are only GROUP BY keys. The aggregate groups by the foreign key, the lookup table is joined to its groups, and a second aggregate merges them (TPC-H q9's `nation`). Only one-argument `sum`, `min` and `max` qualify. A `sum` over a 128-bit input moves only when the input is a DECIMAL of at most 19 digits, whose subtotals stay below 10^38; a wider DECIMAL or a HUGEINT keeps the join. For a floating-point `sum`, a grouped lookup column must be the join key, a PRIMARY KEY or a top-level physical Parquet column the planner proves distinct and non-NULL in the current files (at most 64 files and 100,000 rows, with default Parquet reader options including INT96 and UTF-8 decoding). On a distributed worker, any pin of some of those files that holds the column declines the proof, because a worker can serve its shard from it. Every pin of those files holding the column must also prove it unique with `pin_table_prove_unique_keys` enabled. This includes partial pins because adding missing columns can retain the pinned values. The join moves only when DuckDB estimates at most 1,000,000 groups and lookup rows, and when the rows it estimates into the aggregate would stop carrying at least one GPU's downgrade threshold of lookup columns, so small data keeps its plan. The test-only `SET` variable exists when the process starts with `SIRIUS_ENABLE_TEST_OPTIONS=1`. Otherwise set `sirius.operator_params.enable_late_dimension_join` in YAML. |
| `enable_complete_group_having` | true | Distributed execution: when the Parquet footers prove a GROUP BY key never spans two row groups (apart from row-group boundary values), apply the HAVING above the merge to each scan batch's partial groups before the exchange (TPC-H Q18). |

Eligible GROUP BY and TOP_N merge pipelines are fused automatically. This is an engine-owned plan
policy rather than a user configuration choice; see
[Merge fusion](physical-plan-generation.md#merge-fusion).

The CONCAT output-batch target is derived from effective GPU capacity. Advanced
benchmark and test envelopes may still override `concat_batch_bytes` in YAML
under `sirius.operator_params`, but it is not a normal session setting.

Runtime distinct-build probing is also engine-owned and is temporarily disabled pending #1600.

Dense count-join is enabled by default and can be disabled with
`sirius.operator_params.enable_dense_count_join: false`. Both inputs are FULL barriers and are
hash-partitioned on the join key, so one partition of each input plus its workspace must fit one
GPU task. Its histogram budget is engine-owned and applies per partition task.

### GPU Admission

| Variable | Default | Description |
|----------|---------|-------------|
| `admission_bytes_per_gpu` | 0 (off) | Target projected input bytes per GPU, counting the columns a scan outputs and those it reads only for filters, and the bytes its streaming sources hold; `0` disables the estimate, leaving the allocation to `topology.gpus_per_query` |
| `avg_variable_column_bytes` | 32 | Per-row width assumed for variable-width columns (not fixed-size `ARRAY`s, which are sized from their element type and length) when estimating input bytes; must be greater than zero |

Both take effect from the next query, since admission runs per query. `avg_variable_column_bytes`
is also read with admission off: the planner sizes the kept side of a `RIGHT SEMI` or
`RIGHT ANTI` join with it. `topology.gpus_per_query`
is YAML-only — it is read once when the GPU memory spaces are configured.

```sql
SET admission_bytes_per_gpu = 34359738368;  -- 32 GiB
```

### Dynamic Filters

Dynamic membership-filter pushdown is automatic and enabled by default. The
clustered-keyset zone-map path is automatic-off by default because it does not
repay its row-level cost on scattered keys. Advanced benchmark and diagnosis
envelopes can override either behavior in YAML under `sirius.operator_params`.

`enable_dynamic_filter` replaces the former `enable_dynamic_filter_pushdown` and the temporary
`enable_dynamic_filter_sip`; the old keys are not aliased — a YAML file still naming them is
rejected as unknown, and the old `SET` variables no longer exist.

| Variable | Default | Description |
|----------|---------|-------------|
| `enable_dynamic_filter` | true | Enable runtime filters for eligible hash joins. Plan-time wiring admits keys by join type (not join mode); at delivery, any join whose build side arrives as one whole batch publishes — a single-partition or broadcast `BUILD_PROBE` build, and a single-partition `STANDARD`/`MIXED_JOIN` build on the same terms. Targets may be probe scans or join-edge endpoints. An eligible build selects a raw exact IN-list for 1–12 supported build rows, otherwise a hash IN-list within the L2 budget or a Bloom. |
| `enable_dynamic_zone_map_filter` | false | Publish build-key min/max filters in addition to membership filters. Parquet scans use them for row-group pruning; duckdb-native scans apply them post-decode. Requires `enable_dynamic_filter`; intended for clustered-keyset workloads. |
| `enable_dynamic_filter_row_group_pruning` | true | Give a whole-build membership filter on a signed integer or `DATE` key its smallest and largest key when a plain Parquet scan consumes it. The scan skips the row groups whose footer statistics lie outside that range before reading them; no row filter is added to the reader. Does not affect zone-map pruning. Requires `enable_dynamic_filter`. |
| `enable_dynamic_filter_multi_partition` | true | Accumulate a Bloom filter for a non-broadcast HASH build with more than one partition. Requires `enable_dynamic_filter`, a build fed through a FULL barrier (an `ORDER BY`-fed build never accumulates), and working peer DMA between every pair of replica GPUs. |
| `dynamic_filter_domain_coverage_threshold` | 0.9 | Positive finite threshold. Before constructing filters or accumulated partials, skip an eligible key when the complete build covers at least this fraction of its unfiltered row domain. Native scans use catalog bounds and genuine uniqueness proofs; matching materialized Parquet pins may supply exact row counts and per-column `unique_cols` usefulness hints. Unknown/zero domains and builds exceeding the domain disable the gate. Values above 1.0 disable it; exactly 1.0 fires only at full coverage. `0.45` is an explicit measurement profile, not the production default. |
| `dynamic_filter_inlist_max_l2_fraction` | 0.125 | Finite threshold in [0, 1]: maximum estimated cuco-set size for the exact hash IN-list, as a fraction of the smallest probe-GPU L2. Larger sets use Bloom when supported. For keys not handled by the raw IN-list, 0 selects Bloom when supported, while 1.0 reproduces the legacy L2-fit rule only when L2 size is known. If L2 size is unknown, the hash IN-list is ineligible and selection falls back to Bloom or no membership filter. The 0.125 default comes from a GB300 residency sweep: hash-set probe cost is flat below ~0.28 of L2 and degrades beyond it, while Bloom was at least 2.2x faster at every swept set size. |
| `dynamic_filter_keep_threshold` | 0.9 | Finite threshold in [0, 1] for disabling post-decode filtering once a measured split keeps more than this fraction of its rows; 1.0 keeps filtering always on. |

Accumulation holds each GPU's arrays, at most four times `scan_task_batch_size`, until safe release after build tasks drain; published filters can remain until query teardown. The arrays are not spillable. Publication also allocates short-lived scratch on the final PARTITION task's allocator: at most two transfer chunks (8 MiB each at most) per contributing non-root GPU. The task's ignore-limit policy may admit that scratch beyond its reservation against global capacity. Initialization admission failure or safely recoverable scratch OOM skips the optional filter. The multi-partition switch is a YAML setting; like the other switches in this section, its `SET` variable exists only when the process starts with `SIRIUS_ENABLE_TEST_OPTIONS=1`.

The `SET` variables `enable_dynamic_filter`, `enable_dynamic_zone_map_filter`,
`enable_dynamic_filter_row_group_pruning` and `enable_dynamic_filter_multi_partition` are
registered only when the process explicitly enables
Sirius test options; they are not part of the normal user surface. The three thresholds are always
registered.

### Distributed Execution

Distributed execution is experimental: these settings can change or go away between releases.
They exist in builds from source only: a released extension (built with
`SIRIUS_DISTRIBUTION_DEFAULTS`) does not register them.

See [Distributed Execution](distributed-sirius.md). The exchange belongs to the process, not the
connection: with `sirius_exchange_peers` already set, `SET sirius_exchange_worker` connects it and
waits for every peer; set the other way round, the first distributed query connects it. Once it is
connected, none of these settings can change, on any connection.

| Variable | Default | Description |
|----------|---------|-------------|
| `sirius_exchange_peers` | `''` | `host:port` of every worker's exchange listener, comma-separated in worker order. Empty, or one entry, runs in one process. |
| `sirius_exchange_worker` | 0 | This process's position in `sirius_exchange_peers`. |
| `sirius_exchange_host_staging` | `auto` | How exchange writes reach a peer. `auto`: over the NVLink fabric where it reaches the peer (`sirius_exchange_mnnvl`), else over TCP lanes to workers on other hosts, and through a pinned shared-memory mirror to same-host GPUs without peer access, or, from a GPU without NVLink on a host of more than two workers, to same-host peers that keep a mirror. `never`: the fabric where it reaches the peer, else NIXL to every peer, other hosts included. `always`: the mirror for every same-host peer and TCP lanes to other hosts, also where the fabric reaches. `remote`: TCP lanes to every peer (tests). On a cluster with RDMA between hosts and no fabric memory, set `never`: direct NIXL writes are faster than lanes there. Same on every worker; set it before `sirius_exchange_worker`, which connects. |
| `sirius_exchange_mnnvl` | `auto` | `auto`, `require` or `off` put the exchange's rings in fabric memory, so that GPUs on other nodes of the NVLink domain write them over NVLink. `auto` falls back to `cudaMalloc` with a warning; `require` fails instead. Same on every worker. |
| `sirius_exchange_frame_bytes` | 8388608 | The exchange's frame size; a positive multiple of 256 up to 1 GiB. One write covers up to half of the smaller of a peer's receive frames and the send frames, or one frame over TCP lanes. For NVLink between nodes use 16777216, with 32 send frames and 16 receive frames per peer. Same on every worker. |
| `sirius_exchange_send_frames` | 16 | Send frames, shared by all peers; they bound the bytes in flight. Same on every worker. |
| `sirius_exchange_recv_frames_per_peer` | 8 | Receive frames (credits) each peer may fill; ring memory grows with this times the peers. A TCP lane carries one frame, so fewer frames than lanes leave lanes idle. Same on every worker. |
| `sirius_exchange_tcp_lanes` | 0 | TCP lanes per worker to workers on other hosts (at most 64). 0 shares 16 among the workers on this host, at least 2 each. Set it before `sirius_exchange_worker`. |
| `sirius_distributed_query_id` | 0 | Number of the next distributed query, which numbers its exchange streams. Set by the [gateway](distributed-gateway.md) on every worker; it must increase, and gaps are fine. 0 numbers queries per process. |

### Pinned Tables

Pinned-table zone-map capture and pruning are automatic. The advanced YAML escape hatch is under
`sirius.operator_params` for benchmark and diagnosis envelopes; it is not a normal session choice.

| Variable | Default | Description |
|----------|---------|-------------|
| `enable_pinned_zone_map_pruning` | true | Capture pinned-chunk zone maps at pin time and use them to prune cached scans. |

Setting the YAML value to `false` before startup avoids the extra GPU reductions and creates a
statless entry. Enabling it later does not add statistics to that entry; re-pin the table with
the setting enabled. See
[Pinned-table zone maps](scan.md#zone-maps) for supported types, pruning, and re-pin behavior.

The direct DuckDB `SET` override is registered only when the process explicitly enables Sirius
test options; it is not part of the normal user surface.

### Pinned-Table Compression (Simpatico)

Prefer the per-call `pin_table(..., compression => true/false)` argument for a specific pin. The
variables below supply the default for calls that omit the argument and configure plan lookup and
retention gates.

| Variable | Default | Description |
|----------|---------|-------------|
| `pin_table_compression` | true | Default for `pin_table` calls that omit the `compression` argument. |
| `pin_table_input_compression_plan_dir` | (empty) | Optional directory of per-table Simpatico plan overrides (`<table_name>.<ext>`, multi-column plan DSL). If no readable, nonempty matching file is found, plans are selected automatically; a selected plan that does not cover the pinned columns leaves the pin raw. No effect on spill compression. |
| `pin_table_compression_min_batch_size_bytes` | 1 MiB | Minimum uncompressed batch size below which pin-table compression is skipped. |
| `pin_table_compression_max_compressed_fraction` | 0.75 | Discard the compressed form and pin uncompressed when the compressed size exceeds this fraction of the original (compression saved too little). Spill compression uses `spill_max_compressed_fraction` instead. |
| `pin_table_compression_min_table_device_fraction` | 0.05 | Select plans automatically for a GPU-tier pin only when its uncompressed size is at least this fraction of its GPUs' memory; store a smaller one uncompressed; host pins are not gated; `0` disables. |
| `pin_table_prove_unique_keys` | true | Prove pinned parquet columns distinct at pin time and use those facts as join-key proofs (single-pass distinct hash join) and as late materialization's proof for a group-by-rowid ride. Affects pins and plans made after it is set. |
| `pin_table_unique_exact_max_bytes` | 0 (auto) | Cap on the values retained across all columns for the pin-time exact uniqueness check; `0` uses 10% of the GPU memory space capacity. |

Both size gates are evaluated on the narrowed table when compressed materialization is active.
See [Compressed Pinning](compressed-pinning.md) for tier selection, plan authoring, and results.

### Spill Compression (Simpatico)

| Variable | Default | Description |
|----------|---------|-------------|
| `spill_compression` | false | Store batches the downgrade executor spills to the host or disk tier Simpatico-compressed. Applies to the whole process, not just the session. See [Spill compression](#spill-compression-siriuscompression) for the YAML-only gates. |

### Late Materialization

| Variable | Default | Description |
|----------|---------|-------------|
| `enable_late_materialization` | true | Carries a pin-order rowid instead of scanned values for an eligible GPU-tier pinned table, restoring them at the far end. |
| `late_materialization_min_boundaries` | 4 | Minimum port crossings a ride must save; nonnegative integer. |
| `late_materialization_min_value_x_boundaries` | 128 | Minimum net bytes per row times crossings saved; nonnegative integer. |
| `late_materialization_count_defer` | false | Allow null-free columns read only by COUNT to remain deferred. |
| `late_materialization_min_value_compressed` | 1 | Minimum deferred bytes per row for compressed origins; nonnegative integer. Matches the ordinary value floor by default. |

See [Late Materialization](late-materialization.md#configuration) for the mechanism
and results.

### Grouped Aggregation

The specialized path applies only to eligible batches and otherwise uses cuDF's group-by.

| Variable | Default | Description |
|----------|---------|-------------|
| `enable_low_cardinality_groupby` | true | Grouped aggregation with at most 64 groups over one or two one-character string keys uses a dedicated kernel instead of cuDF's hash group-by. |

### Meld Execution Units

Only in a build with `SIRIUS_ENABLE_MELD_UNITS`, which needs Meld's source tree in
`SIMPATICO_MELD_SOURCE_DIR` and turns on `SIMPATICO_ENABLE_MELD`, Simpatico's Meld decoders, with
it; the `release-meld` preset sets both (`pixi run make release-meld`, with Meld checked out beside
Sirius). Sirius is pinned to the Meld commit `SIRIUS_MELD_COMMIT` in
`cmake/sirius-dependencies.cmake`: configuring refuses a checkout that does not contain it, unless
`SIRIUS_MELD_COMMIT_CHECK` is off, and warns about one past it.

| Variable | Default | Description |
|----------|---------|-------------|
| `meld_units` | false | Hand an aggregate, grouped or not, whose input is filters and projections over a table scan to Meld, which computes its per-batch partial over each scanned batch as one compiled unit in place of those operators; Sirius merges the partials across batches as before. Takes effect when a plan is built. Meld computes `COUNT(*)`, `COUNT`, `SUM`, `MIN`, `MAX` and `AVG` of a column, grouped by one set of integer, date, decimal or `VARCHAR` keys, over filters and projections of comparisons, `BETWEEN`, `IN`, `CASE`, casts, `+`, `-` and `*` of floating point and decimal values, `LIKE`, `substring` and the year of a date. It does not support floating point keys, grouping sets, `DISTINCT`, ordered, `FIRST` or `STDDEV` aggregates, a `SUM` or `AVG` other than of floating point or decimal values, a `MIN` or `MAX` of `VARCHAR`, `BOOLEAN` columns, or columns in other physical carriers; what it refuses runs as before. The pass logs at info level each aggregate Meld takes, and at debug level why it left the rest. Over a table pinned compressed on the GPU (`pin_table_compression`), a scan with no filter or column order of its own hands the unit its batches still compressed, and Meld decodes the columns whose layout it reads inside the unit, with no decoded copy. Meld reads strings through cuDF's 32-bit or 64-bit offsets in place, so a batch whose column holds more than 2 GB of characters, or a host pin's strings, which Sirius moves to the GPU through 64-bit offsets, stays on the GPU. |

### Fused Scan Filtering

| Variable | Default | Description |
|----------|---------|-------------|
| `enable_fused_scan_filter` | true | Fuse eligible row filters into compressed scan decoding; retain the ordinary decode and residual filter when ineligible. |
| `fused_scan_diagnostics` | false | Promote fused-scan decision traces to INFO and enable decoder diagnostics on stderr. |
| `fused_scan_max_selectivity` | 0.35 | Maximum surviving-row fraction for ordinary compaction. |
| `fused_scan_full_route_max_selectivity` | 0.10 | Maximum surviving-row fraction when decoding full-width outputs. A batch that also has a dictionary output uses `fused_scan_max_selectivity` instead, if larger. |
| `fused_scan_index_walk_max_selectivity` | 0.15 | Maximum surviving-row fraction for the survivor-index walk. |
| `fused_scan_max_membership_sources` | 3 | Maximum join-filter probes carried by one decode; nonnegative integer. Zero disables these probes. |

Selectivity thresholds must be finite and greater than zero; values above one are accepted,
and a small positive index-walk threshold effectively disables that route.

The former master environment variables `SIRIUS_EXP_LATE_MAT`, `SIRIUS_EXP_FUSED_SCAN_FILTER`,
and `SIRIUS_EXP_LOWCARD_GROUPBY` are no longer read. Migrate overrides to these settings:

```sql
SET enable_late_materialization = false;
SET enable_fused_scan_filter = false;
SET enable_low_cardinality_groupby = false;
```

The former experimental threshold and diagnostic variables are also no longer read. Defaults
are unchanged; migrate overrides using this mapping:

| Retired environment variable | SQL / YAML setting |
|---|---|
| `SIRIUS_EXP_LATE_MAT_MIN_BOUNDARIES` | `late_materialization_min_boundaries` |
| `SIRIUS_EXP_LATE_MAT_MIN_VALUE_X_BOUNDARIES` | `late_materialization_min_value_x_boundaries` |
| `SIRIUS_EXP_LATE_MAT_COUNT_DEFER` | `late_materialization_count_defer` |
| `SIRIUS_EXP_LATE_MAT_MIN_VALUE_COMPRESSED` | `late_materialization_min_value_compressed` |
| `SIRIUS_EXP_FUSED_SCAN_DIAG` | `fused_scan_diagnostics` |
| `SIRIUS_EXP_FUSED_SCAN_MAX_SEL` | `fused_scan_max_selectivity` |
| `SIRIUS_EXP_FUSED_SCAN_TIERB_MAX_SEL` | `fused_scan_full_route_max_selectivity` |
| `SIRIUS_EXP_FUSED_SCAN_K4_MAX_SEL` | `fused_scan_index_walk_max_selectivity` |
| `SIRIUS_EXP_FUSED_SCAN_MAX_MEMBER` | `fused_scan_max_membership_sources` |

See [Low-Cardinality Grouped Aggregation](optimizations.md#low-cardinality-grouped-aggregation) for the mechanism and its measured effect.

### Runtime Data Size Estimation

Runtime estimation projects the total bytes that will reach an input port from measured upstream
ratios. Its current consumer is the grouped-aggregation `PARTITION`, which can overlap with its
producer after an estimate is available. The disabled path retains the original `FULL` barrier.

The partition logs its sizing basis (`projected`, `upstream-complete`, or `measured`) and final
error. See [Data Size Estimation](data-size-estimation.md) for the design.

```sql
SET enable_runtime_size_estimation = true;   -- off by default
```

### Transparent Execution

| Variable | Default | Description |
|----------|---------|-------------|
| `gpu_execution` | true | Enable transparent GPU execution for plain SQL queries. When enabled, supported queries are automatically intercepted and executed on the GPU. When disabled, only explicit `CALL gpu_execution('...')` uses the GPU. |
| `sirius_s3_header_signing` | false | Sign S3 requests whose credentials come from a DuckDB secret in the `Authorization` header instead of a presigned URL. Needed for endpoints that refuse presigned URLs. See [scan.md](scan.md#s3--object-store-backend). |

When `LOAD sirius` cannot load a CUDA backend, the loader registers `gpu_execution` with default
`false` and rejects `SET gpu_execution = true` and `CALL gpu_execution(...)` with the reason, which
`SELECT fallback_reason FROM sirius_status()` also shows.

### Debug

| Variable | Default | Description |
|----------|---------|-------------|
| `enable_duckdb_fallback` | true | Fall back to DuckDB CPU execution on Sirius errors. Gates plan-time fallback (unsupported operator/type) and runtime fallback for transparent SELECT, plus explicit `CALL gpu_execution(...)`. Unsupported COPY options can fall back during planning; transparent [Parquet COPY](parquet-output.md#failure-and-cleanup) never replays runtime failures because files may already be visible. Set to `false` to surface Sirius errors instead of falling back. Queries that read `s3://` never fall back. |
| `enable_regex_jit_impl` | true | Use JIT regex implementation |
| `like_swar_fastpath` | true | Dispatch `%lit1%lit2%...%` LIKE/NOT LIKE patterns to the SWAR digram fast-path kernel instead of `cudf::strings::like` |


## Key Files

| File | Purpose |
|------|---------|
| `src/sirius_config.hpp` | Config class, operator_params, thread pool configs |
| `src/config.hpp` | Static config flags |
| `src/sirius_extension.cpp` | SET variable registration |
| `src/scan_manager/config.hpp` | Scan manager config (thread pool, IO reactors, readahead, object store) |
| `cucascade/include/cucascade/io/cache/config.hpp` | Read-path caching config (`scan_manager.cache`: mode, eviction policy, prefetching-cache tunables) |
| `cucascade/include/cucascade/io/uring/config.hpp`, `io/rest/config.hpp`, `io/tls/config.hpp`, `io/object_store_config.hpp` | Per-backend IO / TLS / object-store sub-configs (cuCascade) |

## Tuned profile: GB300, TPC-H SF1000 host-pinned

Measured 2026-07-31 (72-core GB300, 256 GB HBM, 3 hot iterations, results
byte-identical to defaults). Relative to the stock config the following
deltas help:

```yaml
sirius:
  executor:
    scan_manager:
      memory_prefetcher:     # requires the memory prefetcher (PR #1181)
        enable: true
        num_threads: 3       # 2 is the swept default; 3 buys q21 ~3% under 8 pipeline threads
    pipeline:
      num_threads: 8         # default was 4 when measured; cliff at 12 (q1/q6 regress)
```

On the REST backend physical GET sizing is adaptive within
`rest.min_segment_bytes` / `rest.max_segment_bytes`, and fragmented cache fills
respect whole-chunk boundaries. Data GETs are bounded by a stall detector
(`stall_speed_limit_bytes` / `stall_time_s`) rather than by a whole-transfer
deadline, so a large transfer does not time out merely because a link is slow.
`pipeline.num_threads` 4 → 8 helps task-parallel aggregation
queries (q1 -16%, q12 -14%). The prefetcher block overlaps pinned-cache
uploads with compute (see `scan_manager.memory_prefetcher` above).

The knobs that did NOT help on this hardware, all measured full-suite:
prefetcher `min_free_fraction` below 0.4, prefetcher threads above 3,
pipeline threads above 8. The H2D interconnect sustains ~350-380 GB/s
regardless of stream count; past these settings the link, not scheduling,
is the bound.

### Metadata worker NUMA placement and asynchronous Parquet preparation

The existing `scan_manager.num_threads` budget is divided across eligible NUMA domains
associated with configured GPUs. When `num_threads` is omitted or null, its initial default
is 18; after discovering eligible domains, initialization
raises that default if necessary to provide at least one worker per domain. An explicitly
supplied value is never raised: initialization rejects it when it cannot cover all eligible
domains. Each worker binds once, before accepting work; there is no per-operation affinity
guard or extra coalescing pool. cuCascade discovers the process's main-thread CPU affinity
and its effective cgroup v2 CPU allowance. Configuration resolution saves their intersection
as the startup CPU boundary shared by metadata placement, worker startup and lazy REST and
exchange construction. GPU-local CPU sets and explicit pool affinity may narrow this boundary;
they cannot expand it. Reserved REST-reactor CPUs remain excluded from worker pools, subject
to the documented explicit-affinity fallback.

A `taskset` or `numactl --cpunodebind` launch is honored through the main thread's mask, even
when several processes share a broader cgroup. A later single-CPU DuckDB worker mask does not
replace that boundary. Capture occurs at engine configuration resolution: the embedder must
preserve the launch mask on the main thread until then. Changing the main thread's affinity
before capture changes the boundary; this mechanism cannot reconstruct historical launch
settings. Native/coordinator workers start lazily from the saved mask, and each startup scope
restores its caller's previous affinity on success and failure without changing CUDA/TLS state.
If the deployment cpuset shrinks before lazy startup, coordinator/native workers, the
dedicated coordinator runner, and lazy REST/exchange construction use the nonempty subset
the kernel grants from the saved boundary and log the narrowed mask. They never substitute
the creating thread's narrower mask or expand beyond the saved boundary. An empty subset
still rejects startup; dormant worker pools may retry after the allowance is restored.

cuCascade resolves cgroup2 mount roots and inherited effective cpusets. If cgroup discovery is
unavailable, it retains the main-thread affinity with a diagnostic. If the main thread's mask
cannot be read, it falls back to caller affinity with a diagnostic. A known empty intersection
fails initialization; no broader mask is substituted. Missing GPU-local topology uses the
permitted CPU boundary and reports the locality fallback. CPU restrictions do not select GPUs
or change memory-binding policy, and processes sharing a socket are not automatically assigned
exclusive CPU or memory shares.

Each preparation source selects a stable coalescing domain from the query's eligible GPU
domains. A manager-wide cursor rotates the starting domain across queries, including
independent single-source scans; each query rotates within its own eligible GPU-domain set.
If CPU restrictions leave none of the query's GPU-local domains available, the query uses
the first permitted manager domain instead. That domain may be remote from all of the
query's GPUs; CPU restrictions still apply. This exception also applies when a per-query
GPU limit selects only GPUs whose local domains were excluded.
Independent metadata jobs rotate across the query's eligible domains, so a single source
can use metadata workers in multiple domains. Each whole job executes in its assigned domain;
plain Parquet creates one metadata job per file. There is no persistent file-to-domain mapping,
so separate jobs referencing the same file may use different domains. A source's Parquet
coalescer operations retain their stable domain. Workers do not steal domain-routed jobs from
other domains. Metadata may therefore be produced in a different domain from its coalescer.
This routing does not select I/O reactor or driver queues. Final GPU batch placement is unchanged;
CPU placement does not imply page migration or pin all batches to one GPU.

The query dispatcher alternates pending metadata and coalescing work when both are ready.
Running metadata I/O is not preempted: a domain whose workers are all blocked on reads can
still delay coalescing. No worker waits for another job in the pool. Trace logs report
coalescing queue and execution duration; storage/concurrency qualification must check both.

Thread counts are separate budgets. `scan_manager.num_threads` counts only the shared
metadata/coalescing workers. Asynchronous Parquet/Iceberg attempts additionally use the
manager's `preparation.coordinator_workers` control pool (one worker by default, started
lazily). Setting that value to zero instead starts one coordinator thread per asynchronous
or reader attempt. Native reads use their own `preparation.native_reader_workers` pool
(two workers by default, started lazily). Each uring or REST reactor is another worker;
reactor counts are per IO context. These workers are additional to pipeline, task-creator
and downgrade threads. Pool defaults are independently sized and capped; the scan-manager
default of 18 is not a total process thread cap and does not subtract coordinator, native-reader
or additional IO-context workers.

Completed coalescing operations are consumed in rotating source order, with at most one
completion per control turn. This prevents a repeatedly ready first source from bypassing
later ready sources. Shared admission can still delay work before an idle domain worker
receives it; class alternation and rotating consumption provide no wall-clock latency bound.
