# simpatico_codegen

GPU-accelerated columnar compression library and CLI for the `.hpln` file format.

Compresses tabular data column-by-column using composable GPU codecs — delta, RLE, bitpack,
Frame-of-Reference (FOR), zigzag, dictionary, ALP, ALP_RD, Snappy, LZ4, Deflate,
nvcomp-Cascaded, bitcomp, ANS, OnPair (`onpair`, `onpair_strings`), bitextract/bitjoin —
specified via a human-readable plan DSL.

## Requirements

- NVIDIA GPU (Turing or newer)
- [pixi](https://prefix.dev/)
- CUDA 12.9 or CUDA 13.x

## Quick start

Simpatico is built and tested as part of Sirius. Initialize the build submodules
as shown in the [source quick start](../../../docs/README.md#quick-start). From
the Sirius repository root:

```bash
pixi run make
pixi run build/release/test/cpp/sirius_unittest "[compression]"
```

On CUDA 12 systems, add `-e cuda12` to each `pixi run` command and use `pixi shell -e cuda12` instead of `pixi shell`.

## Standalone CLI and tests

The standalone build produces the `simpatico` CLI and the dedicated Simpatico CTest suite.
It uses the Sirius repository's default CUDA 13 Pixi environment.

```bash
# From the Sirius repository root:
cd src/compression/simpatico_codegen
pixi run cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
pixi run cmake --build build --parallel
pixi run ctest --test-dir build --output-on-failure
pixi run ./build/simpatico --help
```

To invoke `simpatico` directly for an interactive session, activate the environment once:

```bash
# From the Sirius repository root:
pixi shell
cd src/compression/simpatico_codegen
./build/simpatico --help
```

## CLI: `simpatico`

```
simpatico <mode> [options]

Modes:
  benchmark   Timed compress+decompress (Parquet/binary/CSV input, plan file)
  explore     BFS cascade search for the best plan for a single column
  compress    Compress input to a .hpln file (--verify round-trips it)
  decompress  Decompress a .hpln file to Parquet (--verify checks vs source)
  plan        Print each column's compression plan (DSL) from a .hpln file
```

Run `simpatico <mode> --help` for per-mode options.

### Explore — find the best compression plan

```bash
# Find the best plan for column 0 of a Parquet file
pixi run ./build/simpatico explore --input data.parquet --col 0

# All columns of a Parquet file
pixi run ./build/simpatico explore --input data.parquet \
    --beam-width 200 --max-depth 8 > data.plan

# Binary i64 column
pixi run ./build/simpatico explore --input prices.bin --dtype i64
```

Output is a plan DSL block per column, separated by `---`.

### Compress

```bash
# --verify decompresses in-memory and checks the round-trip matches the input
pixi run ./build/simpatico compress \
    --input data.parquet --plan data.plan --out data.hpln --verify
```

### Decompress

```bash
pixi run ./build/simpatico decompress --input data.hpln --out data_out.parquet

# --verify checks the decompressed table against a source file
pixi run ./build/simpatico decompress --input data.hpln --verify data.parquet
```

### Plan

```bash
# Print the plans reconstructed from the serialized file
pixi run ./build/simpatico plan --input data.hpln
```

### Benchmark

```bash
pixi run ./build/simpatico benchmark --input data.parquet --plan data.plan \
    --warmup 5 --iters 20

# Full-table parallel mode (8 threads)
pixi run ./build/simpatico benchmark --input data.parquet --plan data.plan \
    --mode full-table --threads 8 --csv-out results.csv
```

## Plan DSL

Each file contains one DSL block per column, separated by `---`.
Lines beginning with `#` are comments.

```
# Single-column example — delta + RLE + bitpack
input -> delta -> differences
delta.differences -> rle -> values, runs
delta.differences.values -> bitpack
delta.differences.runs -> bitpack
```

### Bit-field split and join (`bitextract` / `bitjoin`)

`bitextract` splits one packed fixed-width column into several named bit-field sub-columns;
`bitjoin` is the inverse, re-joining N inputs back into one (the only multi-input plan step).
Fields are laid out **MSB-first** in the order listed. Splitting a value into low-entropy
fields — e.g. a float's sign / exponent / mantissa — often lets each field compress far
better than the whole would.

```
# Split an f32 column into IEEE-754 fields, then compress each independently
input -> bitextract_f32 -> sign, exponent, mantissa
bitextract_f32.exponent -> rle -> values, runs
# ...

# Re-join three fields back into an f32 (bitjoin is a multi-input step)
bitextract_f32.sign, bitextract_f32.exponent, bitextract_f32.mantissa -> bitjoin_f32 -> rejoined
```

Operator names carry the packed type and the field widths:

- **`bitextract_[<type>_]<fields>`** — the packed type is the **input** and is optional at the
  front: `bitextract_1sign_8exponent_23mantissa`, or the float aliases
  `bitextract_f16|f32|f64`, which expand to the IEEE-754 sign/exponent/mantissa layout.
- **`bitjoin_<fields>_<type>`** or **`bitjoin_<type>`** — the packed type is the **output** and
  is required at the end.
- Each field token is `<bits><name>` (e.g. `8exponent`). Recognised type tokens: `u8`–`u64`,
  `i8`–`i64`, `f32`, `f64`.
- On a `bitjoin` input, an explicit source bit range may be given per token as
  `<path>_<hi>:<lo>` (e.g. `input_7:4`); the default is the field's natural `[n_bits-1:0]`.
  Example: `input_3:0, input_7:4 -> bitjoin_u8 -> swapped` swaps the two nibbles of a byte.

Supported packed widths are 8/16/32/64 bits, and each extracted field's output type is the
smallest unsigned int that holds it. `compress` records the real column type in the stored
`.hpln` DSL, so decompression round-trips exactly even when the plan omitted the type prefix.

## C++ library API

Include `api/simpatico_codegen.hpp` and link against `simpatico`:

```cpp
#include "api/simpatico_codegen.hpp"
#include "api/compressed_table_io.hpp"

// Compress
auto ct = simpatico::compress_with_plan(table_view, plan_dsl, stream, mr);
simpatico::write_compressed_table(ct, "out.hpln");

// Decompress
auto ct2  = simpatico::read_compressed_table("out.hpln", stream, mr);
auto out  = simpatico::decompress(ct2, stream, mr);

// Explore
#include "explore/compression_explorer.hpp"
simpatico::exploration_config cfg;
auto result = simpatico::explore_column_compression(col_view, cfg, stream, mr);
// result.plan_dsl  — best cascade DSL
// result.compression_ratio
```

## JIT kernel cache

The fused compress/decompress kernels are generated as CUDA-C++ source at runtime — one
kernel per compression-tree *shape* — then compiled with NVRTC and cached for reuse. The
beam-search explorer enumerates hundreds of thousands of candidate shapes, so this cache is
what makes runtime codegen practical.

Both cache levels use one compilation identity, specified in [CACHE_FORMAT.md](CACHE_FORMAT.md).
The request identifies the rendered source, program name, architecture, actual ordered NVRTC
options, and whether the embedded headers are supplied; a source that defines several kernels
is one request, and each kernel is resolved from its compiled module by entry symbol. The
environment identifies both project JIT headers and the complete CCCL bundle, plus the reported
NVRTC major/minor version. XXH3-128 makes accidental collisions unlikely, not impossible.

1. **In-memory** (per process, thread-safe): request digest → compiled module. The embedded
   environment is fixed within the binary, so it is not copied or rehashed on warm lookups.
2. **On-disk** (persistent, shared across processes and runs): each cubin is stored as
   `<dir>/v3/<environment-id>/<request-id>.cubin`. On a hit the cubin is loaded directly,
   skipping compilation of the requested kernel. The reader validates the record's length,
   size limit and payload checksum before CUDA loading. Invalid storage records and
   reported CUDA load errors fall through to a fresh compile.

Lookup order per shape: in-memory → on-disk → NVRTC compile (a fresh compile then populates
both levels). Concurrent cold requests for one shape share a single disk load or compile within
a process; separate processes may still compile redundantly.

Shared and static builds use `nvrtcVersion` major/minor; same-version compiler patches
intentionally retain disk reuse. Compiler/builtins files and static archives are not hashed,
and no loader/procfs scan or builtins-loading probe is needed. CUDA runtime/driver tags,
provider/linkage labels, and host-object epochs are not identity inputs. The target SM is
already keyed through the effective compiler options; a compatible CUDA driver is still
required. A version-query failure reports the NVRTC error, rather than identifying the
compiler as version zero. Disk-disabled compilation and memory hits do not query the version.
Storage errors remain best-effort cache misses; they do not suppress a version-query error.
Replacing the compiler or runtime while a process is running is not supported.

First disk use in each process touches the current environment, removes recognized legacy
flat entries, and prunes old environments. Keep the current environment plus the three newest
others, with a one-hour grace period for additional environments. Only recognized v2/v3 records
and cache temporaries are removed; unrelated files, nested content, unknown versions, and
symlinks are preserved. Pruning is best effort, not a strict directory/byte cap or live-process
lease: a long-running older process can lose disk reuse or a pending publication and recompile.
Memory hits and later disk hits neither refresh timestamps nor rerun pruning.

`codegen::jit::clear_jit_disk_cache()` remains explicit maintenance with writers stopped.
It removes recognized legacy/v2/v3 records and abandoned temporaries across all environments,
including the current one, regardless of age. Already-loaded kernels are unaffected.

Disk records carry a length and payload checksum, validated before CUDA loading.
Publication uses an exclusively created, unique temporary file followed by rename.
Failed writes/close/rename remove only that writer's temporary file. Missing, unreadable,
truncated, corrupt, or incompatible entries are misses; successful compilation repairs
the entry without first deleting another writer's destination. No power-loss durability
is promised. Cubins larger than 256 MiB skip persistence but remain usable in memory.
Use a trusted cache directory: checksums detect corruption, not malicious tampering.
A complete valid record copied under the wrong request filename still passes the payload
checksum; the record does not embed or verify the requested compilation identity.

The format and cleanup details are in [CACHE_FORMAT.md](CACHE_FORMAT.md). Header providers
remain embedded and libcudf-aligned on CUDA 12 and 13; NVRTC bundled-header adoption is
separate work.

### Self-contained JIT (no header tree at runtime)

NVRTC compiles source *at runtime*, so it needs the headers the generated kernels `#include`.
Rather than require a CUDA toolkit / CCCL header install on the deployment machine, every
header NVRTC needs is **embedded into the binary** and handed to NVRTC as named in-memory
headers (`nvrtcCreateProgram`):

- the two project headers (`codegen/decode/rle_block.cuh`, `codegen/stdint_shim.hpp`), embedded
  by `cmake/embed_jit_headers.cmake`;
- the complete installed CCCL library trees (`cuda/`, `cub/`, `thrust/`, and `nv/`),
  embedded by `cmake/embed_cccl_headers.cmake`, including internal and extensionless headers.

A source that includes none of these headers is compiled without them when its caller sets
`CompileOptions::embedded_headers = false`; NVRTC otherwise spends a few milliseconds of every
compilation registering the bundle.

Simpatico links to `cudf::cudf`, inheriting libcudf's CCCL headers and namespace/feature
definitions through its exported CMake targets. CMake also supplies the embedding script
with the evaluated include directories from `CCCL::CCCL`. This supports both installed
packages and source checkouts with separate CUB, Thrust, and libcudacxx include directories.
For nonstandard installations, use the usual CMake package discovery settings such as
`CMAKE_PREFIX_PATH` or `cudf_DIR`.

Each bundle has one XXH3-128 identity over sorted logical names and normalized
header contents (CRLF/CR become LF). CMake invokes the package-provided `xxhsum -H128`
at build time; runtime identity code uses xxHash header-only, with no xxHash shared
library dependency. Pixi supplies `xxhash`; vcpkg supplies the headers and a host
`xxhash[xxhsum]` tool. Header edits, additions, removals, and renames rebuild the bundle.

The embedded libraries are the approved runtime header inventory. No runtime include
directory override is supported, and source-directory include lookup is disabled.
To change the library headers, rebuild Sirius. This is not a compiler security sandbox.

As a result the runtime JIT needs **no CCCL/CUDA headers on disk** — only the driver and the
`libnvrtc` runtime (which the Sirius vcpkg build links statically via the `nvrtc` overlay port).

### Meld decode backend

`SIMPATICO_CODEGEN_BACKEND=meld` compiles plain decoders of bitpack, FOR, zigzag and raw
trees with Meld instead of NVRTC; everything else stays with NVRTC. `shadow` runs both and
compares them on the decode's stream without waiting; the session's `finish()` throws where they
differ. Build with [Meld](https://github.com/NVIDIA/meld), Sirius's `meld` submodule:

```bash
git submodule update --init --depth=1 meld
pixi run make release-meld
```

### Environment variables

| Variable | Effect |
| --- | --- |
| `SIMPATICO_JIT_CACHE_DIR` | On-disk cache location. Default: `${XDG_CACHE_HOME:-$HOME/.cache}/simpatico/jit`. Set to `off`, `0`, or empty to disable the on-disk cache (in-memory only). |
| `SIMPATICO_JIT_STATS` | If set, prints `compiles / mem_hits / disk_hits / compile_ms / joined` for requested kernels at exit (`joined` = requests that waited for an identical request already compiling or loading), and Meld's counts in a build with Meld. |
| `SIMPATICO_CODEGEN_BACKEND` | `nvrtc` (default), `meld` or `shadow`; see "Meld decode backend". |
| `CODEGEN_JIT_DUMP_CUBIN` | Debug: if set to a path, writes the compiled cubin there. |
| `CODEGEN_JIT_DUMP_ENCODE_SOURCE` / `CODEGEN_JIT_DUMP_DECODE_SOURCE` | Debug: if set to a path, writes the rendered encode/decode CUDA source there. |

If no writable `HOME`/`XDG_CACHE_HOME` is available and `SIMPATICO_JIT_CACHE_DIR` is unset,
the on-disk cache is disabled automatically (the in-memory cache still applies).

## Running tests

```bash
pixi run ctest --test-dir build --output-on-failure
pixi run ctest --test-dir build -R roundtrip --output-on-failure
```
