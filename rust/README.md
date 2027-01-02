# Sirius Rust bindings

Crates for driving [Sirius](https://github.com/sirius-db/sirius) from Rust.

| Crate | Role |
|-------|------|
| [`sirius-sys`](crates/sirius-sys) | Raw C ABI declarations, owning handles, and native library linking. |
| [`sirius`](crates/sirius) | Public Rust API for configuration and physical plan construction. |
| [`sirius-plan-builder`](crates/sirius-plan-builder) | Safe bindings for constructing and inspecting physical plans. |
| [`sirius-substrait`](crates/sirius-substrait) | Translates binary Substrait plans into Sirius physical plans. |
| [`sirius-ffi`](crates/sirius-ffi) | Existing C++ FFI bridge, execution wrappers, and object-store bindings. |

Before [#2436](https://github.com/sirius-db/sirius/pull/2436), `sirius` and
`sirius-sys` referred to the C++ bridge. These names now refer to the public C ABI
crates; the existing C++ bridge lives in `sirius-ffi`.

CMake uses Corrosion to build `sirius-engine` as a single Rust static library
for libsirius. It includes the Quent telemetry bridge and `sirius-substrait`.
The `sirius-telemetry-browser` crate is not part of the engine; it just exposes
the Sirius analyzer to a static Quent viewer.

## Plan construction

The [plan example](crates/sirius/examples/plan.rs) builds a local Parquet scan with
a caller-supplied schema, filters rows where `id > 10`, and prints the plan.
Construction checks expression types and scopes without opening the file or initializing a GPU.
The C++ wrapper and the Rust builder call the same C plan functions, implemented in
`src/c_api/plan.cpp`. The same native object files supply the shared library,
the static support archive, and the standalone builder tests.

## Substrait consumer

Call `sirius::Plan::try_from_substrait(&bytes)` to import a serialized Substrait
protobuf. It returns an owned plan or a `sirius::PlanError`. Translation works
before a context exists or the source file is opened. Inspect the result with
`Plan::describe()`. The engine-side `SubstraitConsumer::from_plan` also accepts
a decoded protobuf plan. To obtain the public plan type from a successful import,
use `let plan: sirius::Plan = SubstraitConsumer::from_plan(&decoded)?.into();`.

The consumer tests link against a host library containing the native builder.
The public Rust and C++ import methods call the C importer in libsirius. The
Rust facade enables the `sirius-sys/substrait-import` feature for that call.
Direct users of `sirius-sys` who set `default-features = false` must enable
`substrait-import` to call `handles::plan::Plan::try_from_substrait`.

Corrosion sets `SIRIUS_BUILDING_ENGINE=1` when compiling the embedded translator.
In that build, `sirius-sys` leaves the native calls unresolved and omits the
owning configuration wrappers. For shared builds, the native builder objects
are part of `libsirius.so`. For static builds, the CMake target links the Rust
engine archive followed by `libsirius_plan_native.a`, which provides the plan,
error, and ABI version functions. An application can link the existing Sirius
CMake target and call the importer without referencing any builder functions itself.

The 16 MiB limit applies to the serialized protobuf. Decoding repeated fields
can require more memory, and exhaustion during decoding can abort the process.

The consumer accepts one root over a single local Parquet file with an explicit
schema of nullable i64 columns. Both byte-range fields must be zero, the Sirius
whole-file encoding. A read filter or a `FilterRel` can compare an input column
with an i64 literal using the standard Substrait comparison URN. Root names must
match the scan schema. Relation hints, output remapping, and other relation or
expression kinds return an error.

## Configuration

Build a validated, immutable configuration without initializing GPUs:

```rust
use sirius::{ConfigError, ContextConfigBuilder};

fn load_config() -> Result<sirius::ContextConfig, ConfigError> {
    ContextConfigBuilder::from_yaml("sirius.yaml")?.build()
}
```

Use `ContextConfigBuilder::new()?.build()?` for built-in defaults. Both the
builder and configuration implement `Clone` to create independent handles
sharing immutable settings. The file is read only by `from_yaml()`; later file
changes do not affect a loaded builder. Configuration errors retain their
I/O, YAML syntax, or invalid-setting category in `ConfigError`.

The `sirius` crate forbids unsafe Rust. It uses owning handles in
`sirius_sys::handles` to call the C ABI. Those handles manage native reference
counts and copy diagnostics before releasing them. Building `sirius`
and `sirius-sys` requires no C++ compilation. The configuration types
implement `Send` and `Sync`: they may be moved or shared between threads,
including concurrent building and cloning.

## Existing execution and object-store API

Use `sirius-ffi` for the existing execution API:

```rust
use sirius_ffi::SiriusContext;
```

`SiriusContext::fragment()` returns a `Fragment`, the binding of `sirius::ffi::Fragment`: one
plan fragment of a multi-fragment query, with declared input and output streams, `relay_from`
between fragments and an Arrow result. A fragment keeps its engine alive and can be moved to
another thread. Each fragment owns a connection. Independent builds serialize with each other and
direct Substrait calls. Execution uses the runtime's configured query limit.

After closing every input, call `run()` or submit asynchronously. The thread that owns the
fragment waits for retirement. Another thread can share the returned `Cancellation` handle
and call `cancel()` while the owner waits, even before admission. Dropping the fragment
requests its own cancellation and joins the worker. Dropping the handle leaves it running.

```rust
let mut fragment = ctx.fragment()?;
fragment.build(&plan)?;
let stop = fragment.start()?;
let worker = std::thread::spawn(move || {
    fragment.wait()?;
    fragment.result_to_arrow()
});
// The caller can now request stop.cancel() independently.
let result = worker.join().expect("fragment owner panicked")?;
```

A rejected `start()` returns `SiriusError::Submission`. A failed execution returns
`SiriusError::Execution` from `wait()`. Use the typed status for cancellation, allocation
failure, source errors and other failures. Diagnostic text can be empty. A successful
`wait()` permits result collection or relay. Each execution can be joined once.

The raw C++ bridge is available through
`sirius_ffi::bridge` and re-exported from the `sirius-ffi` crate root, including
`ObjectStoreConfigArgs` and its factories. StarRocks and Doris use this crate.
This API remains supported without deprecation warnings while the public C API
adds execution support.

### Shared admission

Use a single `Arc<SharedAttempt>` for a local query attempt. Call `admit()` once
on a dedicated blocking path. On another thread, obtain a fragment from the attempt,
publish its `ExecutionControl` and call `prepare_shared()`. Only `BuildState::Built` permits
submission. Read the control version before preparing. On pending maintenance, call
`wait_for_change` with that version and retry. Admission and the end of maintenance
both wake this wait. There is no implicit timeout.

A successful `submit_parked()` accepts the execution even if admission is pending.
Give the unique fragment to a waiter. The scheduler reads the control version and tries
to activate. If admission or a route is pending, it waits on the observed version and
rechecks. A route notification alone cannot activate the fragment. Use the typed
`wait()` result for success or failure. Finish the attempt once all its fragments
have been joined or dropped. The host owns membership and cancellation policy.
See [shared admission through the FFI](../docs/super-sirius/streaming-fragments.md#shared-admission-through-the-ffi).

## Building and testing

Standalone consumers link a Sirius library artifact. Only `sirius-ffi` compiles a C++20
bridge and requires a matching C++ toolchain. Build Sirius first, then use cargo:

```bash
pixi run make                       # builds the Sirius extension (+ artifact + headers)
# build + link the tests (no GPU needed):
pixi run cargo test --locked --no-run --manifest-path rust/Cargo.toml -p sirius -p sirius-sys -p sirius-ffi -p sirius-plan-builder -p sirius-substrait
```

The `sirius-ffi` execution tests need a GPU; the public configuration and plan tests do not
initialize the engine. Point the runtime loader at the build-tree library:

```bash
LD_LIBRARY_PATH="$PWD/build/release${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  pixi run cargo test --locked --manifest-path rust/Cargo.toml -p sirius -p sirius-sys -p sirius-ffi -p sirius-plan-builder -p sirius-substrait
```

## Documentation

Build with the isolated Pixi docs environment:

```bash
pixi run -e docs docs-rust
```

Open `build/docs/rust-target/doc/sirius/index.html`. The task builds the `sirius`
and `sirius-sys` references without native compilation or linking. The
`sirius-ffi` reference is excluded from publication.

## Linkage

`build.rs` discovers the Sirius artifact under `$SIRIUS_BUILD_DIR` (default
`build/release`) and links one Sirius library:

- By default, `libsirius.so` supplies its dependencies through `DT_NEEDED`.
- The `static` feature requires an externally bundled `libsirius.a`. The current
  CMake build installs separate archives. The bundle must include the objects
  from `libsirius_plan_native.a` along with the engine and its other dependencies.
  With a suitable bundle, the C++ standard library is linked separately. This
  feature alone does not produce a fully static executable. Applications must also supply any native
  dependencies not bundled in their archive (including the NVIDIA driver libraries).
  Bundles containing duplicate DuckDB symbols require
  `-C link-arg=-Wl,--allow-multiple-definition` on the final binary; this flag is
  applied to these crates' own targets but not propagated to dependent applications.

`sirius-sys/build.rs` supplies library linking for both API paths.
`sirius-ffi/build.rs` compiles the execution bridge against the public `include`
directory. Configuration and plan construction use the C declarations in
`sirius-sys/src/c_api.rs`. Neither path includes internal engine headers.

## Environment

- `DOCS_RS` — when set, skip Sirius's native build and link steps for documentation or binding maintenance.
- `SIRIUS_BUILD_DIR` — Sirius build tree (default `build/release`).
- `CONDA_PREFIX` — set by `pixi`; used to find the shared library's dependencies.
- `CARGO_NET_GIT_FETCH_WITH_CLI=true` — only on machines whose git config rewrites
  `https://github.com/` to SSH (the telemetry crate's `quent` git dep otherwise
  fails libgit2's ssh-agent path). CI is unaffected.

## Maintaining the C bindings

Raw declarations are checked in under `sirius-sys/src/generated.rs`. Enable the
maintainer-only `generate-bindings` Cargo feature to regenerate them in `build.rs`
using the pinned bindgen library. Normal builds do not compile bindgen or need
libclang.

After changing the public C headers, run
`pixi run --locked -e bindings generate-bindings` and commit the result. The task
uses the pinned Clang environment and sets `DOCS_RS=1` to skip native linking.
Generation checks that Linux amd64 and arm64 produce identical declarations.
CI regenerates the file and uses `git diff --exit-code` to detect drift.

Opaque handle definitions remain handwritten to preserve their thread-safety and
pinning restrictions. Generation rejects new opaque handles until those definitions
and the generator blocklist are updated. The ABI version accessor retains its safe Rust wrapper.
All other function declarations and status values come from the C headers.
Include new public headers in `bindgen/wrapper.h`, and add new functions to the
explicit exports in `c_api.rs`.

## Checking unsafe Rust with Miri

Install or update the nightly interpreter:

```bash
rustup toolchain install nightly --profile minimal --component miri --component rust-src
cargo +nightly miri test --locked --manifest-path rust/Cargo.toml -p sirius -p sirius-sys --test miri
```

Select `--test miri` to run the ownership tests without a GPU or native library.
Run the doctests with ordinary `cargo test` against the native implementation.
The test executables supply Rust-owned C ABI stand-ins so Miri can inspect pointer
access, ownership, diagnostic lifetimes, and failure cleanup. They do not model
YAML parsing or validate C++/CUDA behavior. The native configuration, plan and
GPU suites continue to check the real library. Legacy `sirius-ffi` is outside
this Miri suite.
