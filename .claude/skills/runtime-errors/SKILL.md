---
name: runtime-errors
description: >
  Use this skill when a Sirius query crashes, segfaults, hangs, throws an exception, or unexpectedly
  falls back to CPU. Also use when you see CUDA errors, std::bad_alloc, or the process gets killed.
  Diagnoses issues using log analysis, cuda-gdb, AddressSanitizer, and NVIDIA Compute Sanitizer.
argument-hint: "[sql-query-or-file] [--timeout 30]"
disable-model-invocation: true
---

# Runtime Error Analyzer

Diagnose crashes, segfaults, exceptions, hangs and fallback triggers from logs, targeted debug
logging, cuda-gdb and sanitizers, re-running the query to confirm.

References:

- `.claude/skills/_shared/build-and-query.md`: build presets, installing a debug library and
  rebuilding the wrapper (`wrapper_build_dir`), the SQL run command, trace logging and its flush
  caveat, scope and cleanup rules.
- `docs/super-sirius/debugging.md`: tool choice, ASan/TSan options, Compute Sanitizer usage and
  its pooled-allocation blind spot, the crash backtrace handler, core dumps and gdb.
- `common-segfaults.md` (this directory): known segfault patterns.
- [references/sirius-failure-causes.md](references/sirius-failure-causes.md): Sirius thread
  components and known hang and runtime-error causes. Read it once the first pass has narrowed the
  failure.

## Triage

1. Use the supplied query, inputs and error description; ask only for details needed to
   reproduce. Parse `--timeout` (default 30 seconds).
2. Classify the failure:
   - Query never returns or process stuck: **Hang Path**.
   - Killed by SIGSEGV or SIGBUS, or stderr has a `*** SIGSEGV`/`*** SIGBUS` banner (the crash
     handler exits with status 1, and may print only the raw-frames banner): **Segfault Path**.
   - Exception, error message, unexpected fallback or non-zero exit: **Runtime Error Path**.

Pick the steps the evidence supports. Sanitizer builds, debugger sessions and repeated runs are
expensive; weigh them against the user's resources.

Every path starts with a trace-logged run using the shared run command and a fresh
`SIRIUS_LOG_DIR`. Capture stderr as well as the log. Because the log flushes periodically, the
last entries before a hang or crash may be missing; do not read the last logged line as the
failure point without corroboration.

To narrow a failure below what logs and backtraces show, insert
`SIRIUS_LOG_TRACE("[SIRIUS_DIAG] <location>: reached");` and bisect: function entry points first,
then blocks within the last function reached, then lines. For data at the suspect point, use the
batch inspectors in `src/debug_utils.hpp` (`debug_schema`, `debug_nulls`, `debug_head`,
`debug_stats`, ...) at the operator's input and output. They log at debug level, only inspect
batches in the GPU tier, print NULLs explicitly, and catch their own exceptions, so they are safe
to call on suspect or corrupted batches.

---

## Hang Path

Usual causes are deadlocks, infinite loops, unsatisfied CUDA stream dependencies, or a wait on a
condition that is never signaled.

### Phase 1: Reproduce and capture last-known state

1. Prefix the run command with `timeout <TIMEOUT>`. Exit code 124 means the timeout elapsed;
   confirm whether the query is hung or only slow.
2. From the last log entries, find the active pipeline stage, which threads logged last, and
   whether the last operation was a lock, kernel launch, allocation or queue wait.
3. Patterns:
   - **Deadlock:** several threads each waiting on a lock or condition, no progress.
   - **Infinite loop:** the same entry repeated, or a counter growing without bound.
   - **CUDA sync hang:** last entry is a stream, device or event synchronize; a kernel may be
     stuck or a stream dependency unsatisfied.
   - **Queue starvation:** the Task Creator waits for completed tasks, but none are submitted or
     completed.

### Phase 2: Targeted debug logging

Bracket suspect locks, CUDA synchronization calls and queue push/pop with before/after trace
statements, and add iteration counters inside loops. A "before" without its "after" identifies
the blocking lock or sync; a counter that keeps growing identifies the loop.

### Phase 3: cuda-gdb live attach

For thread-level hangs that logs do not explain. Use a `relwithdebinfo` or `clang-debug` library
with a rebuilt wrapper. Start the query in the background without a timeout, wait until it hangs,
find the DuckDB process ID (the Pixi process may be a wrapper around it), then:

```bash
pixi run cuda-gdb -p "$HANG_PID" -batch -ex "thread apply all bt" -ex "info threads" -ex quit
```

If attaching is not possible, launch under `cuda-gdb --args` and interrupt once it hangs.

- Find threads blocked in `pthread_mutex_lock`, `pthread_cond_wait`, `futex` or CUDA sync calls
  and map them to Sirius components.
- For a deadlock, identify the lock cycle. For a CUDA hang, check whether a kernel is still
  running or a stream waits on an event that was never recorded.
- Kill the process started for the investigation.

---

## Segfault Path

Sirius installs a handler (`src/util/segfault_backtrace_handler.cpp`) that prints a demangled
backtrace of the faulting thread to stderr on SIGSEGV or SIGBUS, and to
`$SIRIUS_LOG_DIR/segfault_backtrace.txt` when that is set. Always capture it first.

### Phase 1: Capture the automatic backtrace

1. Run with trace logging, piping stderr through `2>&1 | tee "$SIRIUS_LOG_DIR/segfault_output.txt"`.
2. Read the block from `*** SIGSEGV — backtrace from faulting thread ***` (or `SIGBUS`) to
   `*** end backtrace ***`; it includes the faulting thread ID.
3. The top frames in Sirius code are the crash location. Read that source, decide whether the
   crash is CPU-side or GPU-side, and compare against `common-segfaults.md`. Use the trace log to
   see which pipeline, operator and data were being processed.

If the backtrace clearly identifies the cause, report it. If it ends in external libraries without
symbols, in a GPU kernel or in a generic location such as an allocator, bisect with trace
statements and debug utilities around the area it points to.

Then branch:

- **CPU-side** (orchestration, scheduling, memory management): Phase 2a.
- **GPU-side** (during or after a kernel launch, cuDF call or GPU memory operation): Phase 2b.
- **Unclear:** Phase 2a first, since ASan is faster to act on, then 2b if it finds nothing.

For crashes that move between runs or only appear under concurrency, TSan (see the debugging doc)
finds the race that ASan only sees after the corruption.

### Phase 2a: AddressSanitizer (CPU-side)

Build `clang-asan` and reproduce in `build/clang-asan/test/cpp/sirius_unittest` with the
CUDA-compatible `ASAN_OPTIONS` from the debugging doc. This does not instrument the SQL wrapper;
say so if the issue cannot be reproduced as a unit test. Inspect the bad-access and allocation
stacks, then trace the source.

### Phase 2b: Compute Sanitizer memcheck (GPU-side)

Run the wrapper under `pixi run compute-sanitizer --tool memcheck` with the shared run command.
A normal build works; `clang-debug` adds device line information for Sirius kernels. Look for
out-of-bounds, misaligned and device use-after-free accesses. A clean run does not rule out
overruns between pooled sub-allocations.

### Phase 3: cuda-gdb

Fallback when the sanitizers find nothing, or when you need a full backtrace or stepping.
`relwithdebinfo` reproduces faster; `clang-debug` is better for line-by-line stepping. Put the SQL
in an absolute-path query file:

```bash
pixi run cuda-gdb --batch -ex run -ex bt -ex quit --args "$wrapper_build_dir/duckdb" -unsigned \
  -cmd "LOAD '${wrapper_build_dir//\'/\'\'}/extension/sirius/sirius.duckdb_extension';" \
  <db_path> < /absolute/path/query.sql
```

The debugger sees the signal before Sirius's handler. For GPU-side crashes cuda-gdb can also
inspect device threads and shared memory.

Once the crash site is known, trace the data flow back to where the invalid state originated.

---

## Runtime Error Path

Exceptions, DuckDB errors, CUDA runtime errors, cuDF exceptions, unexpected CPU fallback, or a
non-zero exit without a signal.

### Phase 1: Log analysis

1. Run with trace logging; keep stdout, stderr and the log.
2. Search stderr and the log for `[error]`, `[critical]`, `Exception`, `Error`, `CUDA error` and
   `fallback`. Trace which pipelines and operators ran before the error and what data (tables, row
   counts, types) they processed.
3. Categorize: C++ exception (find the throw site), CUDA runtime error (`cudaErrorXxx`, GPU-side),
   cuDF exception (`cudf::logic_error`, `cudf::cuda_error`), DuckDB error, Sirius fallback (find
   the condition on the fallback path), or assertion failure.
4. Read the source at the error site and work out which state violates its preconditions.

### Phase 2: Targeted debug logging

Log argument values, object state, branch outcomes, data characteristics (row counts, types, null
counts, string lengths) and memory state (allocation sizes, reservations, free GPU memory) at the
error site. Re-run with a new log directory and narrow toward the failing line.

### Phase 3: cuda-gdb

When the throw site is hidden by unwinding or the error is hard to reproduce, use the Segfault
Path Phase 3 command with `-ex "catch throw"` before `-ex run` to stop at the throw site.

---

## Fixes and diagnostic logs

Explain the root cause and proposed fix. If fixing is in scope, apply it, rebuild and rerun the
reproduction. Report the outcome and remaining uncertainty. Remove temporary instrumentation unless
the logging is useful to the requested change.

## Known Segfault Patterns

See `common-segfaults.md` in this directory.

## Scope

Analyze active code in both `namespace sirius` and `namespace duckdb`; see the shared
build-and-query reference.
