# AGENTS.md

Sirius is a GPU-native SQL engine that runs as a DuckDB extension, routing supported SQL
operations to the GPU (via cuDF/RMM/cuCascade) and falling back to DuckDB's CPU execution
otherwise. Once the extension is loaded it **transparently intercepts** normal SQL and runs it
on the GPU — no special syntax needed.

## Contributions & PRs

**The default branch is `main`** — branch and open PRs against it. If your local clone or a
stack still references `dev`, see `CONTRIBUTING.md`'s "Migrating your local clone" section.

Before substantial implementation, search for an existing issue and record the proposed approach
there, following [Issue before PR](CONTRIBUTING.md#issue-before-pr). Open or identify the issue
before opening any non-exempt PR, including a draft. Link every implementing PR (including each
PR in a stack); use `Refs #NNN` for partial work and `Closes #NNN` only when it completes the issue.
For an exempt human-authored PR, explain the applicable exception in its description.

Before opening a PR, read `CONTRIBUTING.md`'s "PR branching strategy" section to determine which
of the three approved paths applies — most work is **Self-contained** (push to a personal fork,
not `origin`); dependent changes use **Stacked PRs**; CI/critical changes that need same-repo
write permissions are the third, narrower exception.

**Doing a chain of dependent changes (Stacked PRs)?** Read `CONTRIBUTING.md`'s "Stacked PRs" and
"Merging a stack" sections first. One thing worth knowing without opening that doc: never use
"Enqueue stack" or `gh stack merge`, they don't reliably work with this repo's merge queue;
stacks merge bottom-up instead.

Before marking **any** PR ready for review (self-contained or stacked), check it against
`CONTRIBUTING.md`'s "PR reviewability" checklist. Open as a Draft until it meets that bar, then
convert to "Ready for review"; converting too early pings a reviewer before there's anything to
review, which is the exact problem that checklist exists to prevent.

## Build & test

Run commands through `pixi run <cmd>` (don't drop into the interactive `pixi shell`) so each
command runs in the activated environment:

```bash
pixi run make                              # library, C++ tests, and DuckDB extension (uses all cores)
pixi run make clean                        # wipe the library and wrapper build dirs

pixi run make test                         # build + run the C++ unit tests (scripts/run_unit_tests.py); make test_debug for debug

pixi run pre-commit run -a                 # all formatting/lint hooks
```

Running tests directly (non-obvious invocations):
```bash
pixi run build/release/test/cpp/sirius_unittest "[path_utils]"  # by Catch2 tag/test name
```

`scripts/run_unit_tests.py` runs the unit tests in parallel shards (2 per GPU), then the
`[multi_gpu]` and late-materialization tests. Arguments after `--` go to every Catch2 process.
Logs go to `build/release/test/cpp/log/<process>/`.

**Python API**: the default Pixi environment includes DuckDB's Python package. Load the built
Sirius extension from Python as shown in [docs/README.md](docs/README.md#python-api).

**Worktrees**: after creating a worktree, run the submodule initialization command in
the [source quick start](docs/README.md#quick-start).

**Agent-assisted SQL fuzzing**: use the repository's
[sirius-fuzz skill](.agents/skills/sirius-fuzz/SKILL.md) for requests to run the fuzzer or check
fuzzing readiness. It selects from the developer's available environments and checks GPU
interception before a bounded run. CLI details live in [test/fuzz/README.md](test/fuzz/README.md).

## Architecture

**Super Sirius** is the live engine: namespace `sirius`, source under [`src/op/`](src/op/) (operators),
[`src/planner/`](src/planner/) (plan builders + [`sirius_physical_plan_generator.cpp`](src/planner/sirius_physical_plan_generator.cpp)), [`src/pipeline/`](src/pipeline/),
[`src/cuda/`](src/cuda/) (GPU kernels). **Before modifying Super Sirius code, read
[architecture-overview.md](docs/super-sirius/architecture-overview.md), then the doc for the
subsystem you are changing** — the [docs README](docs/super-sirius/README.md) maps areas to
docs. The docs carry contracts and rationale; code details in them can lag, so check those
against the source.

The I/O layer (`cucascade::io`: local io_uring, native HTTP/1.1 REST over io_uring with kTLS
or user-space TLS, the pinned `fs_cache`, `cucascade::io::datasource`) comes from the cuCascade submodule, linked as
`cuCascade::cucascade_io` (the `cudf::io::datasource` bridge is in `cuCascade::cucascade_cudf`); [`src/io/`](src/io/) keeps only Sirius glue (`path_utils`, `ioctx_resolver`,
`parquet_helpers`, `s3/sirius_httpfs`). The shared [`src/exec/`](src/exec/) primitives (`semi_future`, `try_t`, `completion_controller`, ...)
re-export `cucascade::exec`; [`thread_pool.hpp`](src/exec/thread_pool.hpp) and [`scoped_dispatcher.hpp`](src/exec/scoped_dispatcher.hpp) retain Sirius's
priority queues and dispatch-failure handling. The io internals are
documented in the doc comments of cuCascade's headers under `cucascade/include/cucascade/io/`.

All new work targets Super Sirius. Memory spilling / CPU fallback is handled by the downgrade executor
([`src/downgrade/`](src/downgrade/), [`src/creator/`](src/creator/)); see [`docs/super-sirius/memory-management.md`](docs/super-sirius/memory-management.md).

## Usage

Load the extension and run normal SQL — Sirius intercepts it transparently and runs supported
queries on the GPU (controlled by the `gpu_execution` setting, on by default):

```sql
LOAD 'sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension';
SELECT ...;                  -- transparently routed to the GPU
-- SET gpu_execution = false;  -- to disable interception
```
