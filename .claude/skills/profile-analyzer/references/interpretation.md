# Interpreting an nsys report

Read this when interpreting the `report.md` / `summary.json` produced by `nsys_analyze.sh` or
`nsys_report.sh`. Section names and column names match the script's output.

## Occupancy

- **100%**: maximum warps per SM; block size and register usage fit.
- **50-100%**: generally acceptable. Check whether the limiter can be relaxed.
- **Below 50%**: potential bottleneck. Check the `limiter` column:
  - `registers`: too many registers per thread. `--maxrregcount` or algorithmic changes that
    reduce register pressure can help.
  - `shared_mem`: shared memory per block limits active blocks. `shmem_b` is the
    driver-allocated amount (aligned to SM partition granularity, often 16KB/32KB/64KB/102KB).
    Reducing shared memory or using dynamic allocation may help.
  - `warps`: block is too large relative to SM warp capacity.
  - `hw_limit`: hit the max blocks per SM (e.g. 24 on Ada Lovelace). The script reads
    `maxBlocksPerSm` from the profile, so this adapts per GPU.
- Low occupancy is not always slow: compute-bound kernels with high ILP can reach peak
  throughput at low occupancy.

## Bandwidth

- **Pinned H2D**: expect 12-14 GB/s on PCIe 4.0 x16. Below 8 GB/s suggests contention or small
  transfers.
- **Pageable H2D**: much slower (~0.05 GB/s). Indicates un-pinned host allocations; a major
  issue if significant data goes through this path.
- **D2D**: internal GPU memory shuffles; 100-400 GB/s depending on transfer patterns.
- **D2H**: usually small volumes (query results); bandwidth similar to H2D.

## GPU utilization

- `kernel_pct_of_query`: kernel time / query execution span (excludes init/cleanup). 40-60% is
  typical; the rest is CPU orchestration, sync waits and memcpy. Below 30% suggests the GPU is
  starved (CPU-, sync- or I/O-bound).
- `kernel_pct_of_ops`: kernel time / Sirius operator time. Above 100% means kernels overlap CPU
  operator orchestration (normal with async execution). Low values suggest CPU-side bottlenecks
  inside operators.
- Stream `busy_pct`: low busy% across many streams means fine-grained parallelism; high busy% on
  few streams means load imbalance.

## Host memory

- Init-time allocations are separated from query-runtime allocations.
- `cudaHostAlloc` during init (10+ seconds) is a one-time cost, shown under Init/Cleanup
  Overhead. It often dominates total CUDA API time.
- `cudaHostAlloc` in the during-query section is a problem: synchronous allocation during active
  queries stalls the pipeline.
- `cudaStreamSynchronize` is typically the dominant API cost during query execution: CPU time
  waiting for GPU work.

## Device allocation (cudaMalloc)

- The cudaMalloc section counts raw `cudaMalloc` calls split into `init` / `during_query` /
  `cleanup` (`cudaMallocHost` is excluded; it is a host pinned allocation).
- `during_query > 0` is the red flag. Sirius allocates GPU memory through the RMM pool; a raw
  `cudaMalloc` on the hot path bypassed the pool and forces a device-wide sync. New code paths
  that allocate outside the pool are a frequent source of unintended slowdowns.
- On a warm run expect `during_query = 0`. Cross-reference GPU Kernel Attribution to find which
  operator window the call falls in. `nsys_compare.sh` flags any per-query increase, including
  0 -> N.
- `init` allocations (pool priming at startup) are normal.

## Register spill

- `local_bytes_per_thread > 0` means the kernel spills registers to local memory, which lives
  in global/L2 memory and is much slower.
- A red flag for hot kernels. Reduce register usage, simplify kernel logic, or use
  `__launch_bounds__` to guide the compiler.

## NVTX domains and attribution

Most Sirius ranges, including the pipeline task wrapper and operators such as top-N and filter,
go to the named `sirius` NVTX domain (`sirius::nvtx_scoped_range` in `src/telemetry/nvtx.hpp`);
a few still use `nvtx3::scoped_range` and land in the default domain 0. Domain IDs are assigned
per capture: find the Sirius one by name in the report's NVTX Domain Summary.

`nsys_analyze.sh` still takes domain 0 as Sirius for the query window, the per-operator tables
and operator -> kernel attribution. Until it uses the `sirius` domain, an operator can run and
be missing from those sections, and the query window can be wrong; cross-check them against the
per-domain breakdown before drawing conclusions. Other domains come from libraries (libcudf,
libkvikio, cuFile, CCCL) and vary with what the run used.

Operator -> kernel attribution correlates runtime API calls to kernels through
`CUPTI_ACTIVITY_KIND_RUNTIME.correlationId`; a kernel belongs to the operator whose NVTX range
contains its launching runtime call.

Stream count reflects the executor's CUDA stream pool, constructed with
`executor.pipeline.num_threads` from the YAML config and acquired with the `GROW` policy
(`src/pipeline/gpu_pipeline_executor.cpp`), so the count depends on config and load.
