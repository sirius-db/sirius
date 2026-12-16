# Paimon deduplicate component benchmark

This standalone experiment for [#2903](https://github.com/sirius-db/sirius/issues/2903)
compares three ways to resolve overlapping primary keys on an already decoded
GPU table. It uses generated data and leaves the SQL engine unchanged.

## Run

The host check needs a C++20 compiler. From the repository root, run

```sh
c++ -O2 -std=c++20 bench/paimon/check.cpp -o ./paimon-check
./paimon-check
```

For the GPU comparison use the Linux x86-64 Pixi environment with CUDA 13
and cuDF 26.12. Run from the repository root on a GPU host.

```sh
pixi run bash -eu -c '
  p="$CONDA_PREFIX"
  work=$(mktemp -d)
  cleanup() {
    rm -f "$work/benchmark"
    rmdir "$work"
  }
  trap cleanup EXIT
  "$p/bin/x86_64-conda-linux-gnu-c++" -std=c++20 -O2 \
    -isystem "$p/include" -isystem "$p/targets/x86_64-linux/include" \
    -isystem "$p/targets/x86_64-linux/include/cccl" bench/paimon/benchmark.cpp \
    -L"$p/lib" -L"$p/targets/x86_64-linux/lib" -lcudf -lrmm -lcudart -ldl -pthread \
    -o "$work/benchmark"
  LD_LIBRARY_PATH="$p/lib:$p/targets/x86_64-linux/lib" "$work/benchmark"
'
```

Both executables fail on a mismatch. Discard partial CSV on any failure.
The host check covers run and row limits, incomplete groups, ordering and
a stale-value predicate. The GPU executable also checks invalid input,
pre-cancellation, allocation failure and a successful retry on the same table.

## Inputs and interpretation

Each group contains complete, strictly key-ascending files with one BIGINT
key, a nonnegative INT64 sequence, INT8 kind and one BIGINT value. All fields
are non-null. Batch ranges describe slices of a single contiguous allocation.
A key may span several files and batches. The implementation retains the
whole group through selection. It rejects ties on (key, sequence) anywhere
in the group. The greatest sequence wins. Kinds 0 and 2 publish a row,
while 1 and 3 suppress it. The CPU reference uses a map and a separate
duplicate check. Every GPU result is compared in key order, including values.

- `narrow` merges keys, sequences, kinds and 32-bit positions, then gathers
  the winning keys and values.
- `full` carries the payload through the merge.
- `sort` sorts the entire group by key ascending and sequence descending.

All three consume the same device table. The two small correctness cases
report one measured sample. Each larger case runs one warm-up and five
measured samples per method, rotating method order. The base run has 131,072
keys. The sparse run changes every hundredth key. Dense runs change every
key. The delete case retracts every fourth key in each later run. In the
skewed case the fifteen later runs touch only the first 4,096 keys and
retract every fourth one.

`wall_us` covers validation, ordering, selection, any gather and stream
completion. Input generation, upload, host verification and output destruction
are outside the interval. `peak_resource_bytes` counts allocations through
the supplied RMM statistics resource, including output. It excludes the
retained input, allocations bypassing the resource, and host memory.

The benchmark assumes complete group membership and a known comparison
rule. The row and run limits bound these synthetic inputs only. Production
admission, independent batch ownership, cancellation during device work,
snapshot binding, Parquet decoding and installed SQL qualification remain
open in #2903. These timings cannot establish end-to-end speedup.
