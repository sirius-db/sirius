# Developing Sirius

The root CMake project builds the Sirius library and its C++ tests.
The separate `sirius-duckdb/` project builds the DuckDB extension against the
installed library. We use `CMakePresets.json` for the engine build configuration
and [Pixi](https://pixi.prefix.dev/) to manage build dependencies.

## Public API documentation

Build the C reference for `include/sirius-c/`, the C++ reference for `include/sirius/`,
and the Rust `sirius` and `sirius-sys` crate references:

```bash
pixi run -e docs docs
```

Open `build/docs/site/index.html` in your browser. The site has a landing page at
`/`, the C reference at `/c/`, the C++ reference at `/cpp/`, and the Rust references at `/rust/`. These paths are relative to the GitHub Pages project URL.

Build individual references with `pixi run -e docs docs-c`,
`pixi run -e docs docs-cpp`, or
`pixi run -e docs docs-rust`.

The isolated `docs` environment supports Linux x86_64 and aarch64, plus macOS on
Apple Silicon (`osx-arm64`). It needs no GPU, engine build, or initialized
submodules. The public Rust references require no C++ compilation. The Rust
task sets `DOCS_RS=1` to skip Sirius's native build and link steps, and treats
Rustdoc warnings as errors. All builds run directly through Pixi tasks, with no
Python or helper script.

The landing page and C/C++ theme follow the system light/dark preference; the Rust
reference uses Rustdoc's built-in themes. Doxygen configuration and styling live
in `docs/Doxyfile.common`, `docs/api/`, and `docs/c/`, and the landing page lives in `docs/site/`. Generated output stays
under `build/docs/`. The `docs` task assembles all three references into a fresh
`build/docs/site/` directory for publication.

The `docs-theme` dependency task downloads [Doxygen Awesome](https://github.com/jothepro/doxygen-awesome-css)
v2.5.0 at commit `46483f1e5a70ffb9ecd3b82d0a1cd1b24edf13da`, verifies the archive's
SHA-256 checksum, and caches its CSS and MIT license under
`build/docs/theme/`. The first build needs network access and `tar`; subsequent
builds reuse the cached assets. The license is included in the generated site.
To upgrade the theme, update the commit, version, and checksum in `pixi.toml`,
then rebuild. Sirius overrides remain in `docs/api/sirius.css`.

The **Docs** workflow builds all three references on pull requests and merge-queue
entries, uploading the combined site as one `github-pages` artifact. Pushes to
`main` build and deploy the site; deployment runs only for those pushes.
For the first deployment, set **Settings → Pages → Build and deployment → Source**
to **GitHub Actions**, and allow `main` in the `github-pages` environment's deployment
rules. The published URL appears on the deployment job.

## Building Sirius

Follow the [source quick start](README.md#quick-start) to clone Sirius and
initialize the submodules for the engine and shared DuckDB extension. The
[standalone build](building.md#building-without-pixi) needs only the engine sources.

Build with Pixi (uses all available cores). The default builds Sirius, its C++ tests,
and the shared DuckDB extension in GCC Release mode:

```bash
pixi run make                        # Sirius and DuckDB extension (GCC Release)
pixi run make release                # Sirius and C++ tests only
pixi run make clang-relwithdebinfo   # Clang RelWithDebInfo
pixi run make clang-debug            # Clang Debug
```

If the build exhausts memory, reduce parallelism:

```bash
CMAKE_BUILD_PARALLEL_LEVEL=8 pixi run make
```

The extension can also be built separately using [its Makefile](../sirius-duckdb/README.md).

Start the built DuckDB shell with Sirius loaded:

```bash
pixi run duckdb
```

Alternatively, load the extension into an existing DuckDB shell:

```sql
LOAD 'sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension';
```

## Pre-commit

Sirius uses [pre-commit](https://pre-commit.com/) hooks to enforce formatting and linting. Install the hooks after cloning so every commit is checked automatically:

```bash
pixi run pre-commit install
```

To run all hooks manually across the whole tree:

```bash
pixi run pre-commit run -a
```

## Testing

Run the full C++ unit test suite (what CI runs):

```bash
pixi run make test
```

Run tests by Catch2 tag or name:

```bash
pixi run build/release/test/cpp/sirius_unittest "[path_utils]"
pixi run build/release/test/cpp/sirius_unittest "strip_file_scheme folds dot, dot-dot and empty segments"
```

### GPU SQL tests

A test that only sends SQL and compares the GPU with DuckDB on the CPU is a
[sqllogictest](https://duckdb.org/docs/stable/dev/sqllogictest/overview) file in `test/sql/gpu`, not
a C++ file. DuckDB's test runner, which the `sirius-duckdb` build produces, runs these files, so a
changed or new file needs no compile. Only the release build produces that runner, so
`make test_debug` and `make test_relwithdebinfo` run the C++ steps and not these files:

```bash
pixi run test-sql                                # every file, two runner processes on each GPU
pixi run test-sql -- test/sql/gpu/cte.test       # one file
```

For a full run, each worker gets a private DuckDB test directory. An unset, empty or `auto`
`DUCKDB_TEST_RUN_ID` lets DuckDB generate the ID, even if `DUCKDB_TEST_CONFIG` sets one.
A named ID becomes `<name>-<invocation UUID>-<worker index>` so overlapping runs can reuse the
same name. Passing arguments after `--` starts one process with the original environment ID.

The wrapper forwards arguments after `--` to DuckDB. A Catch listener in the wrapper build reports
malformed filters and selectors with no matches, even with `--warn NoAssertions`, `--out` or a
different reporter. Rebuild the test runner with `pixi run make` after changing the listener.
Run `pixi run python test/scripts/gpu_runner_selection.py -v` to check both runners on a GPU. The
listener also fails a file that records no Catch assertion or skips a part of itself (an error
that matches `set ignore_error_messages`). A query with an empty expected result makes no Catch
assertion, with or without a label, so a file whose only checks are such queries fails: add a
`statement ok` or a query that returns rows.

Every file follows one pattern (`test/sql/gpu/cte.test` is a short example):

- `load {TEST_DIR}/<name>.duckdb`, because the native GPU scan reads the blocks of a database file,
  and `CHECKPOINT` after the data is loaded.
- `SET enable_duckdb_fallback = false`, so a statement that Sirius cannot plan or run on the GPU
  fails instead of running on the CPU. That alone does not prove a GPU execution: Sirius can also
  leave a statement to DuckDB without an error. The footer checks the total number of GPU
  executions for the file.
- Each query runs inside `foreach gpu false true` with `SET gpu_execution = {gpu}` under one result
  label (`query II rowsort my_label`). The runner fails the file when the CPU and the GPU results
  differ. A label does not take a loop variable: use `reset label` when the query text changes in a
  loop.
- An expected fallback is a `statement error` with `GPU plan generation failed` (plan time) or
  `Sirius GPU execution failed` (run time), followed by the same query with fallback on. A snapshot
  of the counters around that query checks its path: one fallback and no execution at plan time,
  one execution and one replay at run time.
- The expected text of an error on a `gpu_error`, `plan_time_fallback` or `cpu_replay` path, and
  of the same statement on the CPU, is a `<REGEX>:` line. It has to match the whole text, so it
  fails when Sirius adds words around DuckDB's error. A plain expected line matches a part of the
  text. Write the lines of a multi-line error with `\s+` between them.
- The footer of each file states what the whole file does to the counters: the number of GPU
  executions and rebinds, of plan-time fallbacks and of replays, and zero for skips, mismatches
  and replay refusals. A new GPU query adds one execution and one rebind. A failing footer prints the
  numbers it measured. A comment `# path: <name>` above a statement names its path where the
  statement alone does not show it (`gpu`, `gpu_error`, `plan_time_fallback`, `cpu_replay`).
- A label compares the printed values. Round a float aggregate whose last bits depend on the
  reduction order (`round(avg(v), 6)`), and keep a check of result column types in C++
  (`test/cpp/integration/test_gpu_result_types.cpp`).
- A file that runs once for each expression evaluator strategy names the strategies in its
  `foreach strategy` line. A line that lists every strategy stands for the C++
  `each_expression_evaluator_strategy()`: when a strategy is added, add it to those lines
  (`grep -n "foreach strategy.*nvrtc_jit" test/sql/gpu`). The lines with three strategies in
  `division.test` and `timestamp_extraction.test` keep the list that their C++ cases name; do
  not add a strategy there.
- `sirius_execution_stats()` returns the execution counters (rebinds, executions, fallbacks,
  mismatches and `late_failure_no_replay`, the sum of all refusal reasons) as one row, along with
  `failed_compiles`, the number of kernels that NVRTC rejected in the process. The footer checks
  that this count stays unchanged because a rejected kernel can cause a CPU replay that looks
  like a data error. The function requires `SIRIUS_ENABLE_TEST_OPTIONS=1`, which the runner sets.
  Read it into a table (`CREATE TEMP TABLE s AS SELECT * FROM sirius_execution_stats()`) or with
  `gpu_execution = false`. A plain `SELECT` from the function is itself a GPU candidate.

Keep a test in C++ when it asserts on state that no SQL statement can show: operators, plans,
scans, memory, logs, injected faults, threads.

## Using CLion for development

CLion does not natively support pixi environments. One way to circumvent that is to create a custom
toolchain for sirius and load the pixi environment via an environment file. This allows a consistent use of CLion, both
when using natively on a system, or via the remote development workflow. To support this, the `clion-env` task creates a
`sirius_pixi_env_for_clion.sh` file inside the `build` directory (ignored by default).

### First time setup

- Run `pixi run clion-env`. This will generate/update the `sirius_pixi_env_for_clion.sh`.
- Choose correct `CMakeLists.txt`:
    - Open the sirius directory in CLion. CLion will ask how load the project, as a `Makefile` project or a `CMake`
      project, choose `CMake`.
    - Choosing `CMake` project will fail with configure errors, because as detailed earlier, the actual CMake source of
      the project is the `duckdb` submodule dir, but CLion assumes the root `CMakeLists.txt` to be the source.
    - To fix, go to `Tools > CMake > Unload CMake Project`, then open any cpp file in the sirius src dir, a banner will
      showup: `This file does not belong to any project target` with a `Fix` button to the right.
    - Click `Fix` and select `Choose CMakeLists.txt`, and navigate to the `duckdb` subdir and choose its
      `CMakeLists.txt`.
- Add sirius-specific toolchain:
    - Open settings, under `Build, Execution, Deployment > Toolchains` click the `+` button to add a new toolchain. Name
      it something like `Sirius` for easy differentiation.
    - In the upper right corner there should be a link named `Add Environment`. Click it and choose `From File`.
    - Navigate to and select the `sirius_pixi_env_for_clion.sh` inside the build directory.
    - Verify the toolchain has properly inherited the pixi env. Open settings, under
      `Build, Execution, Deployment > Toolchains > Sirius`, the `C Compiler` and `C++ Compiler` should have detected
      the pixi env compilers which can be verified by hovering over the `Detected ...` box.
    - Goto `Build, Execution, Deployment > CMake`, this should have a set to presets already loaded. Duplicate and
      enable the ones you need and make them use the `Sirius` toolchain that has the pixi compilers. We need to
      duplicate the preset profiles to make the use our custom toolchain, as they use the `Default` toolchain by
      default.
- Click `Apply` to save the changes. CLion should now properly configure the project, allowing you to build and debug.

### Alternate setup using CLion

An alternate way to use CLion with the pixi-provided tools (compilers, CMake, ninja, etc.) is
to launch CLion from a shell where the pixi environment is already active, so
that the CLion process inherits the correct `PATH` and environment variables. This works best when one is only using
CLion natively on a machine directly, and not via remote connections.

#### Launching CLion within the pixi environment

Quit all existing CLion instances (more on that below), then inside the
sirius root dir

```bash
pixi shell
/path/to/clion.sh .
```

Where `/path/to/clion.sh` is the **real** CLion launcher, not the JetBrains
Toolbox wrapper (again, more info below). For a typical Toolbox install
on Linux this is along the lines of:

```
~/.local/share/JetBrains/Toolbox/apps/clion/ch-0/<version>/bin/clion.sh
```

You can add a shell function to your `~/.bashrc` (or equivalent) for
convenience:

```bash
real_clion() {
    /path/to/clion.sh "$@"
}
```

Then the workflow simply becomes:

```bash
pixi shell
real_clion .
```

In this case, the Default toolchain can be used as it -- verify it has properly inherited the pixi env: Open settings,
under `Build, Execution, Deployment > Toolchains > Default`, the `C Compiler` and `C++ Compiler` should have detected
the pixi env compilers which can be verified by hovering over the `Detected ...` box.

### Gotchas

1. **Toolbox wrapper does not pass your environment.**
   If CLion was installed via JetBrains Toolbox, the `clion` command on your
   `PATH` is a small wrapper script that talks to the Toolbox App over IPC.
   The Toolbox App then spawns CLion as its own child, so the environment from
   your shell is **not** inherited. Always use the real `clion.sh` launcher
   instead.

2. **An already-running CLion instance will absorb new projects.**
   When `clion.sh` detects a running CLion instance, it hands the "open
   project" request to that existing process (via IPC) and exits. The project
   opens in a new window, but it runs under the environment of the **original**
   CLion process. If you need the pixi environment, **quit CLion entirely**
   before relaunching from `pixi shell`.

3. **The direnv plugin is unreliable.**
   The third-party direnv plugins for JetBrains IDEs
   (`intellij-direnv`, `Better Direnv`) have open compatibility issues with
   recent IDE versions (2024.2+) and appear to be infrequently maintained.
   Launching CLion from an activated pixi shell is more dependable than relying
   on a direnv plugin.
