# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""DuckDB shell processes driven over pipes.

The shell is built at ``sirius-duckdb/build/release/duckdb``; the Sirius extension
is loaded separately.
Each statement is followed by a marker on stdout and on stderr, written with the
shell's dot commands so they never pass through SQL; the JSON result and the
error text are delimited exactly. A timed-out statement gets its shell killed;
the next statement restarts that shell and re-attaches the dataset. GPU sessions
use a separate CPU-only shell for read-only datasets, so CPU timeouts leave the
GPU runtime intact. Datasets are files on disk (in-memory tables never reach
the GPU scan). GPU queries use ``enable_duckdb_fallback = false`` so fallbacks
surface as errors.
"""

from __future__ import annotations

import collections
import json
import os
import pathlib
import queue
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from . import sqltypes as st
from .artifacts import sql_literal, write_json
from .compare import ColumnInfo, ResultSet
from .config import REPO_ROOT
from .schema_gen import Dataset

CANARY_SETTING = "sirius_test_inject_transparent_gpu_error"
SHELL_ENV = "SIRIUSFUZZ_SHELL"
TEARDOWN_SECONDS = 90.0  # a killed shell can take a while to release a large GPU pool
START_TIMEOUT_SECONDS = (
    300.0  # first statement of a new shell, including GPU initialisation
)
UNKNOWN_TYPE = st.SqlType("UNKNOWN", "varchar")  # until DESCRIBE supplies the real one
_SENTINEL = "siriusfuzz"
# After a fatal device error Sirius refuses GPU work until the process restarts. The first
# marker is that refusal, raised for every later query; the second is the fatal error itself.
_GPU_RUNTIME_GONE = "gpu runtime is unavailable"
_GPU_DEAD_MARKERS = (_GPU_RUNTIME_GONE, "cuda context unavailable")
_ERROR_LINE = re.compile(r"^[A-Za-z ]+ Error: ")
_FALLBACK_RULE = "=============================================\n"
_FALLBACK_TITLE = "Error in Sirius GPU execution, fallback to DuckDB\n"


class SessionError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# locating the shell
# --------------------------------------------------------------------------


def find_shell(explicit: str | None, configured: str | None) -> str:
    """The DuckDB shell to drive: ``--shell``, then ``$SIRIUSFUZZ_SHELL``, then the
    configured repository-relative path, then ``duckdb`` on PATH."""
    tried = []
    for source, candidate in (
        ("--shell", explicit),
        (SHELL_ENV, os.environ.get(SHELL_ENV)),
        ("sirius.shell", configured),
    ):
        if not candidate:
            continue
        path = pathlib.Path(candidate).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
        if path.is_file():
            return str(path)
        tried.append(f"{source}={path}")
    on_path = shutil.which("duckdb")
    if on_path:
        return on_path
    raise SessionError(
        "no DuckDB shell found (tried " + ", ".join(tried) + " and PATH); "
        "build Sirius with pixi run make, which produces sirius-duckdb/build/release/duckdb, "
        "or pass --shell"
    )


def check_shell(shell: str) -> str:
    """The shell's version string; raises with the fix when it cannot run."""
    try:
        out = subprocess.run(
            [shell, "--version"], capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SessionError(f"cannot run the DuckDB shell {shell}: {exc}") from exc
    if out.returncode != 0:
        raise SessionError(
            f"{shell} --version failed (exit {out.returncode}): {out.stderr.strip()}"
        )
    return out.stdout.strip()


def discover_sirius_yaml() -> tuple[str | None, str]:
    """The Sirius YAML Sirius itself would pick up, and where it comes from.

    Mirrors Sirius's order: ``SIRIUS_CONFIG_FILE``, then ``./sirius.yaml``, then
    ``~/.sirius/sirius.yaml``. An empty environment variable counts as unset.
    """
    env = os.environ.get("SIRIUS_CONFIG_FILE", "").strip()
    if env:
        return env, "SIRIUS_CONFIG_FILE"
    candidates = [("current directory", pathlib.Path.cwd() / "sirius.yaml")]
    if "HOME" in os.environ:
        candidates.append(
            ("home directory", pathlib.Path(os.environ["HOME"]) / ".sirius/sirius.yaml")
        )
    for source, path in candidates:
        if path.exists():
            return str(path), source
    return None, "none"


def single_select(sql: str) -> bool:
    """Whether ``sql`` is exactly one SELECT/WITH/FROM statement (comments allowed)."""
    text = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    text = re.sub(r"--[^\n]*", " ", text).strip().rstrip(";").strip()
    if not re.match(r"(?is)^(?:\(\s*)*(select|with|from)\b", text):
        return False
    quote = ""
    for ch in text:
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == ";":
            return False
    return True


# --------------------------------------------------------------------------
# the shell process
# --------------------------------------------------------------------------


@dataclass
class ShellResult:
    status: str  # ok | error | timeout | crash
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    error: str = ""  # DuckDB's error text, or the stderr tail after a crash
    log: str = ""  # other stderr lines printed during the statement
    elapsed: float = 0.0
    exitcode: int | None = None


class Shell:
    """A DuckDB shell in batch JSON mode, one statement at a time."""

    def __init__(
        self,
        binary: str,
        log_path: pathlib.Path | None = None,
        env: dict[str, str] | None = None,
    ):
        self.binary = binary
        self.log_path = log_path
        self.env = env
        self.proc: subprocess.Popen | None = None
        self.events: queue.Queue = queue.Queue()
        self.counter = 0
        self.tail: collections.deque[str] = collections.deque(maxlen=400)
        self.exitcode: int | None = None

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        if self.proc is not None:
            self.stop()
        self.events = queue.Queue()
        self.tail.clear()
        self.exitcode = None
        try:
            self.proc = subprocess.Popen(
                [self.binary, "-batch", "-json", "-unsigned"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                env=self.env,
            )
        except OSError as exc:
            raise SessionError(f"cannot start the DuckDB shell {self.binary}: {exc}")
        for stream, name in ((self.proc.stdout, "out"), (self.proc.stderr, "err")):
            threading.Thread(
                target=self._pump, args=(stream, name, self.events), daemon=True
            ).start()
        # Drain startup output with a statement Sirius never intercepts; a SELECT
        # would run on the GPU with fallback still enabled.
        first = self.execute(
            "SET enable_progress_bar = false", timeout=START_TIMEOUT_SECONDS
        )
        if first.status != "ok":
            raise SessionError(
                f"the DuckDB shell {self.binary} did not start: "
                f"{first.error or first.log or first.status}"
            )

    def _pump(self, stream: Any, name: str, events: queue.Queue) -> None:
        log = None
        if self.log_path and name == "err":
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            log = open(self.log_path, "a", encoding="utf-8")
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", "replace")
                if log:
                    log.write(line)
                    log.flush()
                events.put((name, line))
        finally:
            if log:
                log.close()
            events.put((name, None))

    def execute(self, sql: str, timeout: float) -> ShellResult:
        if not self.alive:
            return ShellResult(
                "crash", error="shell is not running", exitcode=self.exitcode
            )
        assert self.proc is not None
        self.counter += 1
        tag = f"{_SENTINEL}-{self.counter}"
        stderr_tag = f"{tag}-stderr"
        # Dot commands never reach SQL, so Sirius cannot intercept the markers. The
        # shell streams JSON rows as they arrive, so a query that fails midway leaves
        # its last output line open; the bare .print closes it before the marker.
        text = (
            f"{sql.rstrip().rstrip(';')}\n;\n"
            f".output /dev/stderr\n.print {stderr_tag}\n.output\n"
            f".print\n.print {tag}\n"
        )
        start = time.monotonic()
        try:
            self.proc.stdin.write(text.encode())  # type: ignore[union-attr]
            self.proc.stdin.flush()  # type: ignore[union-attr]
        except (BrokenPipeError, OSError):
            return self._died(start, [])
        out: list[str] = []
        err: list[str] = []
        got_out = got_err = False
        deadline = start + timeout if timeout > 0 else None
        killed = False
        while not (got_out and got_err):
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                if killed:
                    break
                # SIGINT would end a piped shell anyway; kill it and let the next
                # statement start a fresh one.
                self.kill()
                killed = True
                deadline = time.monotonic() + 5
                continue
            try:
                name, line = self.events.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                if killed:
                    break
                return self._died(start, err)
            if name == "out":
                if line.strip() == tag:
                    got_out = True
                else:
                    out.append(line)
            else:
                self.tail.append(line)
                if line.strip() == stderr_tag:
                    got_err = True
                else:
                    err.append(line)
        elapsed = time.monotonic() - start
        if killed:
            self.exitcode = self.proc.poll()
            return ShellResult(
                "timeout",
                error="killed after exceeding the timeout",
                log="".join(err),
                elapsed=elapsed,
                exitcode=self.exitcode,
            )
        error, log = _split_stderr(err)
        out, banners = _strip_fallback_banners(out)
        if banners:
            log = "\n".join(part for part in (log, "".join(banners).strip()) if part)
        if error:
            # A failure while streaming leaves a partial result on stdout; the error wins.
            return ShellResult("error", error=error, log=log, elapsed=elapsed)
        body = "".join(out).strip()
        if body:
            try:
                parsed = json.loads(
                    _normalize_shell_json_nulls(body),
                    object_pairs_hook=lambda pairs: pairs,
                )
            except ValueError as exc:
                return ShellResult(
                    "error", error=f"unreadable shell output: {exc}", log=body[:500]
                )
            columns = [key for key, _ in parsed[0]] if parsed else []
            rows = [tuple(value for _, value in pairs) for pairs in parsed]
            return ShellResult("ok", columns, rows, "", log, elapsed)
        return ShellResult("ok", [], [], "", log, elapsed)

    def _died(self, start: float, err: list[str]) -> ShellResult:
        """The process ended mid-statement: collect the rest of stderr (the backtrace)."""
        assert self.proc is not None
        self.exitcode = self._reap(10)
        until = time.monotonic() + 2
        while time.monotonic() < until:
            try:
                name, line = self.events.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is not None and name == "err":
                self.tail.append(line)
                err.append(line)
        return ShellResult(
            "crash",
            error="".join(err)[-16000:],
            elapsed=time.monotonic() - start,
            exitcode=self.exitcode,
        )

    def _reap(self, grace: float) -> int | None:
        """Wait for the process to end, SIGKILL after ``grace`` seconds; never raises.

        A killed shell keeps running until the driver has released its GPU pool,
        which can take tens of seconds; the next shell must not start before that.
        """
        assert self.proc is not None
        if grace > 0:
            try:
                return self.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                pass
        self.proc.kill()
        try:
            return self.proc.wait(timeout=TEARDOWN_SECONDS)
        except subprocess.TimeoutExpired:
            return None

    def kill(self) -> None:
        if self.proc is None:
            return
        self.exitcode = self._reap(0) if self.proc.poll() is None else self.proc.poll()

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()  # type: ignore[union-attr]
            except OSError:
                pass
            self.exitcode = self._reap(10)
        else:
            self.exitcode = self.proc.poll()
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None and not stream.closed:
                stream.close()


def _normalize_shell_json_nulls(body: str) -> str:
    """The DuckDB shell prints bare ``NULL`` inside nested LIST/ARRAY JSON values."""
    result: list[str] = []
    quoted = escaped = False
    index = 0
    while index < len(body):
        char = body[index]
        if quoted:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
            result.append(char)
        elif (
            body.startswith("NULL", index)
            and (index == 0 or body[index - 1] in "[:, \t\r\n")
            and (index + 4 == len(body) or body[index + 4] in ",]} \t\r\n")
        ):
            result.append("null")
            index += 4
            continue
        else:
            result.append(char)
        index += 1
    return "".join(result)


def _split_stderr(lines: list[str]) -> tuple[str, str]:
    """DuckDB's error message (from its first ``<Type> Error:`` line on) and the rest."""
    for index, line in enumerate(lines):
        if _ERROR_LINE.match(line):
            return "".join(lines[index:]).strip(), "".join(lines[:index]).strip()
    return "", "".join(lines).strip()


def _fallback_banner_length(lines: list[str], index: int) -> int:
    """The number of lines of the fallback banner at ``index`` (rule, title, optional
    ``Reason:`` line, rule), or 0 if none starts there."""
    if lines[index : index + 2] != [_FALLBACK_RULE, _FALLBACK_TITLE]:
        return 0
    end = index + 2
    if end < len(lines) and lines[end].startswith("Reason: "):
        end += 1
    return end + 1 - index if end < len(lines) and lines[end] == _FALLBACK_RULE else 0


def _strip_fallback_banners(lines: list[str]) -> tuple[list[str], list[str]]:
    """Keep Sirius's stdout-only fallback notice out of the shell's JSON result."""
    output: list[str] = []
    banners: list[str] = []
    index = 0
    while index < len(lines):
        banner = _fallback_banner_length(lines, index)
        if banner:
            banners.extend(lines[index : index + banner])
            index += banner
        else:
            output.append(lines[index])
            index += 1
    return output, banners


# --------------------------------------------------------------------------
# the session
# --------------------------------------------------------------------------


@dataclass
class RunResult:
    status: str  # ok | error | timeout | crash
    result: ResultSet | None = None
    error: str = ""
    elapsed: float = 0.0
    exitcode: int | None = None


class Session:
    def __init__(
        self,
        shell: str,
        extension: str | None,
        sirius_config: str | None,
        db_dir: pathlib.Path,
        worker_id: int,
        cpu_only: bool = False,
        evidence_path: pathlib.Path | None = None,
        log_path: pathlib.Path | None = None,
        extension_explicit: bool = False,
    ):
        self.shell_path = shell
        self.extension = extension
        self.extension_explicit = extension_explicit
        self.sirius_config = sirius_config
        self.sirius_config_mode: str | None = None
        self.db_dir = db_dir
        self.worker_id = worker_id
        self.gpu_available = not cpu_only
        self.evidence_path = evidence_path
        self.shell = Shell(shell, log_path)
        cpu_log = (
            log_path.with_name(f"{log_path.stem}-cpu{log_path.suffix}")
            if log_path
            else None
        )
        self.cpu_shell = (
            Shell(shell, cpu_log, env={**os.environ, "SIRIUS_DISABLE": "1"})
            if self.gpu_available
            else None
        )
        self.cpu_mirror_aliases: set[str] = set()
        self.active_settings: dict[str, Any] = {}
        self.evidence: dict[str, Any] = {}
        self.stage = "evaluation"
        self.current_alias: str | None = None
        self.attached: dict[str, pathlib.Path] = {}
        self.dataset_pins: dict[str, dict[str, dict[str, Any]]] = {}
        self._setting_defaults: dict[str, Any] = {}
        self.sqlsmith_loaded = False
        self.duckdb_version: str | None = None
        self.sirius: str = "none"  # built-in | loaded | none
        self.restarts = 0
        self.timings: collections.Counter[str] = collections.Counter()

    # -- lifecycle -----------------------------------------------------------

    def open(self) -> None:
        self._configure_sirius()
        # Registers the TEST ONLY fault-injection option used as the interception canary.
        os.environ.setdefault("SIRIUS_ENABLE_TEST_OPTIONS", "1")
        self._start()
        if self.cpu_shell:
            self._start_cpu()

    def _configure_sirius(self) -> None:
        if not self.gpu_available:
            self.sirius_config_mode = "cpu_only"
            return
        if self.sirius_config:
            selected = pathlib.Path(self.sirius_config).resolve()
            if not selected.is_file():
                raise SessionError(f"Sirius configuration is not a file: {selected}")
            self.sirius_config = str(selected)
            os.environ["SIRIUS_CONFIG_FILE"] = self.sirius_config
            self.sirius_config_mode = "explicit_yaml"
            return
        ambient, source = discover_sirius_yaml()
        if ambient:
            # Make Sirius's own choice explicit so the session records what it used.
            self.sirius_config = ambient
            os.environ["SIRIUS_CONFIG_FILE"] = ambient
            self.sirius_config_mode = f"ambient ({source})"
            return
        self.sirius_config_mode = "builtin_defaults"

    def _start(self) -> None:
        """Start the shell and restore the session state a previous shell had.

        No SELECT runs before GPU execution is switched off: with Sirius built in,
        a query would otherwise run on the GPU with fallback still enabled.
        """
        self.shell.start()
        self.sqlsmith_loaded = False
        present = self._disable_gpu()
        if self.gpu_available:
            if present:
                if self.extension and self.extension_explicit:
                    raise SessionError(
                        f"{self.shell_path} has Sirius built in and cannot load "
                        f"{self.extension}; use the plain shell from the same build "
                        "as the extension, or drop --extension"
                    )
                self.extension = (
                    None  # nothing was loaded; provenance must not claim it
                )
                self.sirius = "built-in"
            elif self.extension:
                self._load_extension()
                if not self._disable_gpu():
                    raise SessionError(
                        f"{self.extension} loaded but has no gpu_execution setting"
                    )
                self.sirius = "loaded"
            else:
                raise SessionError(
                    f"{self.shell_path} has no Sirius built in and no loadable extension "
                    "was found; build Sirius with pixi run make, or pass --extension "
                    "sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension "
                    "from the same build as the shell, or use --cpu-only"
                )
            # Strict mode: a fallback surfaces as an error instead of a silent CPU run.
            self.execute("SET enable_duckdb_fallback = false")
        self.duckdb_version = self.scalar("SELECT version()")
        for alias, path in self.attached.items():
            read_only = " (READ_ONLY)" if alias in self.cpu_mirror_aliases else ""
            self.execute(f"ATTACH {sql_literal(str(path))} AS {alias}{read_only}")
        if self.current_alias:
            self.execute(f"USE {self.current_alias}")
        for name, value in self.active_settings.items():
            self._set(name, value)
        for alias, pins in self.dataset_pins.items():
            self.execute(f"USE {alias}")
            self._pin_tables(pins)
        if self.current_alias:
            self.execute(f"USE {self.current_alias}")

    def _start_cpu(self) -> None:
        """Restore the CPU-only shell without rebuilding the GPU runtime."""
        assert self.cpu_shell is not None
        self.cpu_shell.start()
        for alias in self.cpu_mirror_aliases:
            path = self.attached[alias]
            self._cpu_execute(f"ATTACH {sql_literal(str(path))} AS {alias} (READ_ONLY)")
        if self.current_alias in self.cpu_mirror_aliases:
            self._cpu_execute(f"USE {self.current_alias}")

    def _cpu_execute(self, sql: str, timeout: float = 120) -> ShellResult:
        assert self.cpu_shell is not None
        result = self.cpu_shell.execute(sql, timeout)
        if result.status != "ok":
            raise SessionError(
                result.error or result.log or f"CPU shell {result.status}"
            )
        return result

    def _disable_gpu(self) -> bool:
        """Switch GPU execution off; False when the shell has no Sirius in it."""
        result = self.shell.execute("SET gpu_execution = false", timeout=120)
        if result.status == "ok":
            return True
        # Since DuckDB 2.0.1, a plain shell knows the setting belongs to the
        # loadable Sirius extension and reports a catalog error until LOAD.
        if (
            "unrecognized configuration parameter" in result.error
            or 'Setting with name "gpu_execution" is not in the catalog' in result.error
        ):
            return False
        raise SessionError(result.error or result.log or f"shell {result.status}")

    def _load_extension(self) -> None:
        try:
            self.execute(f"LOAD {sql_literal(self.extension)}")
        except SessionError as exc:
            hint = ""
            if "built specifically for DuckDB version" in str(exc):
                hint = (
                    " (the shell and the extension come from different DuckDB "
                    "versions; use --shell pointing to sirius-duckdb/build/release/duckdb "
                    "from the same build as the extension)"
                )
            raise SessionError(f"cannot load {self.extension}: {exc}{hint}") from exc

    def close(self) -> None:
        if self.shell.alive:
            try:
                self.drop_dataset()
            except Exception:
                pass
        if self.cpu_shell:
            self.cpu_shell.stop()
        self.shell.stop()

    def set_gpu(self, enabled: bool) -> None:
        if self.gpu_available:
            self.execute(f"SET gpu_execution = {'true' if enabled else 'false'}")

    # -- statements -------------------------------------------------------------

    def _ensure_alive(
        self, state: dict[str, Any] | None = None, cpu: bool = False
    ) -> None:
        shell = self.cpu_shell if cpu else self.shell
        assert shell is not None
        if not shell.alive:
            started = time.monotonic()
            self.restarts += 1
            if self.evidence_path:
                # The supervisor reads how long this step may legitimately take.
                write_json(
                    self.evidence_path,
                    {
                        **(state or {"stage": self.stage}),
                        "operation": "shell restart",
                        "status": "restarting",
                        "started_at": time.time(),
                        "budget": START_TIMEOUT_SECONDS + TEARDOWN_SECONDS,
                    },
                )
            if cpu:
                self._start_cpu()
            else:
                self._start()
            self.timings["shell_restart"] += time.monotonic() - started

    def execute(self, sql: str, timeout: float = 600.0) -> ShellResult:
        """Run a statement that must succeed (setup, settings, data loading)."""
        self._ensure_alive()
        result = self.shell.execute(sql, timeout)
        if result.status != "ok":
            raise SessionError(
                result.error or result.log or f"shell {result.status}: {sql[:120]}"
            )
        return result

    def query(self, sql: str) -> list[dict[str, Any]]:
        result = self.execute(sql)
        return [dict(zip(result.columns, row)) for row in result.rows]

    def scalar(self, sql: str) -> Any:
        result = self.execute(sql)
        return result.rows[0][0] if result.rows else None

    # -- datasets -------------------------------------------------------------

    def load_dataset(
        self,
        ds: Dataset,
        alias: str,
        permutation_seed: int | None = None,
        variants: dict[str, Any] | None = None,
    ) -> None:
        started = time.monotonic()
        self.db_dir.mkdir(parents=True, exist_ok=True)
        path = self.db_dir / f"{alias}.duckdb"
        for p in (path, pathlib.Path(str(path) + ".wal")):
            if p.exists():
                p.unlink()
        self.set_gpu(False)
        self.execute(f"ATTACH {sql_literal(str(path))} AS {alias}")
        self.attached[alias] = path
        self.execute(f"USE {alias}")
        self.current_alias = alias
        self.execute(ds.schema_sql())
        self.execute(ds.data_sql(permutation_seed))
        self.execute("CHECKPOINT")
        self.timings["data_loading"] += time.monotonic() - started
        self.apply_dataset_variants(alias, variants or {})
        if self.cpu_shell and not (variants or {}).get("pin"):
            # Two read-only attachments can share the checked-point database.
            # This lets a CPU timeout kill only the CPU shell.
            self.execute("USE memory")
            self.execute(f"DETACH {alias}")
            self.execute(f"ATTACH {sql_literal(str(path))} AS {alias} (READ_ONLY)")
            self.execute(f"USE {alias}")
            self._ensure_alive(cpu=True)
            self._cpu_execute(f"ATTACH {sql_literal(str(path))} AS {alias} (READ_ONLY)")
            self._cpu_execute(f"USE {alias}")
            self.cpu_mirror_aliases.add(alias)

    def _pin_tables(self, pins: dict[str, dict[str, Any]]) -> None:
        if not self.gpu_available:
            return
        for name, choice in pins.items():
            started = time.monotonic()
            enabled = "true" if choice["compression"] else "false"
            self.execute(f"SET pin_table_compression = {enabled}")
            self.execute(f"SET enable_compressed_materialization = {enabled}")
            self.execute(
                "CALL pin_table(format = 'duckdb', "
                f"name = {sql_literal(name)}, tier = {sql_literal(choice['tier'])})"
            )
            self.timings["pin_setup"] += time.monotonic() - started

    def _parquet_dir(self, alias: str) -> pathlib.Path:
        return self.db_dir.parent / "datasets" / alias

    def apply_dataset_variants(self, alias: str, variants: dict[str, Any]) -> None:
        """Apply saved physical layout after CHECKPOINT, also during replay."""
        self.use(alias)
        for name, row_group_size in variants.get("parquet", {}).items():
            started = time.monotonic()
            folder = self._parquet_dir(alias)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{name}.parquet"
            self.execute(
                f'COPY "{name}" TO {sql_literal(str(path))} '
                f"(FORMAT PARQUET, ROW_GROUP_SIZE {int(row_group_size)})"
            )
            self.execute(f'ALTER TABLE "{name}" RENAME TO "{name}__base"')
            self.execute(
                f'CREATE VIEW "{name}" AS SELECT * FROM read_parquet({sql_literal(str(path))})'
            )
            self.timings["parquet_setup"] += time.monotonic() - started
        pins = variants.get("pin", {})
        self._pin_tables(pins)
        if pins and self.gpu_available:
            self.dataset_pins[alias] = pins

    def use(self, alias: str) -> None:
        self.execute(f"USE {alias}")
        if alias in self.cpu_mirror_aliases:
            self._ensure_alive(cpu=True)
            self._cpu_execute(f"USE {alias}")
        self.current_alias = alias

    def drop_dataset(self, alias: str | None = None) -> None:
        aliases = [alias] if alias else list(self.attached)
        for a in aliases:
            if a in self.cpu_mirror_aliases:
                if self.cpu_shell and self.cpu_shell.alive:
                    self._cpu_execute("USE memory")
                    self._cpu_execute(f"DETACH {a}")
                self.cpu_mirror_aliases.discard(a)
            if self.shell.alive:
                try:
                    self.execute(f"USE {a}")
                    for name in self.dataset_pins.get(a, {}):
                        self.execute(f"CALL unpin_table({sql_literal(name)})")
                    self.execute("USE memory")
                    self.execute(f"DETACH {a}")
                except SessionError:
                    pass
            self.dataset_pins.pop(a, None)
            for suffix in ("", ".wal"):
                p = self.db_dir / f"{a}.duckdb{suffix}"
                if p.exists():
                    p.unlink()
            # Parquet copies of this dataset's tables (apply_dataset_variants).
            shutil.rmtree(self._parquet_dir(a), ignore_errors=True)
            self.attached.pop(a, None)
        self.current_alias = None

    # -- queries --------------------------------------------------------------

    def begin_query(self, sql: str) -> None:
        """Replace the previous query's evidence before evaluating ``sql``.

        The supervisor attributes a worker death to the SQL in the active file, so
        it must name this query even if the worker dies before the first run.
        """
        self.evidence = {}
        self.stage = "evaluation"
        if self.evidence_path:
            write_json(
                self.evidence_path,
                {
                    "sql": sql,
                    "stage": self.stage,
                    "status": "pending",
                    "started_at": time.time(),
                },
            )

    def mark_auxiliary(self, operation: str, input_sql: str) -> None:
        """Replace completed query evidence before non-query reducer work."""
        if self.evidence_path:
            write_json(
                self.evidence_path,
                {
                    "operation": operation,
                    "stage": self.stage,
                    "input_sql": input_sql,
                    "status": "running",
                    "started_at": time.time(),
                },
            )

    def run(self, sql: str, gpu: bool, timeout: float) -> RunResult:
        phase = "gpu" if gpu else "cpu"
        state = {
            "sql": sql,
            "phase": phase,
            "stage": self.stage,
            "settings": dict(self.active_settings),
            "status": "running",
            "started_at": time.time(),
            "budget": timeout + TEARDOWN_SECONDS,  # the run, then a killed shell's exit
            "dataset": self.current_alias,
            "shell_restarts_before": self.restarts,
        }
        out = self._run_once(sql, gpu, timeout, state)
        if gpu and out.status == "error" and _GPU_RUNTIME_GONE in out.error.lower():
            # An earlier query broke the runtime: judge this one on a fresh shell.
            self.shell.kill()
            out = self._run_once(sql, gpu, timeout, state)
        if (
            gpu
            and out.status == "error"
            and any(m in out.error.lower() for m in _GPU_DEAD_MARKERS)
        ):
            self.shell.kill()  # the next run starts a fresh shell
        return self._record(phase, state, out)

    def _run_once(
        self, sql: str, gpu: bool, timeout: float, state: dict[str, Any]
    ) -> RunResult:
        cpu = not gpu and self.current_alias in self.cpu_mirror_aliases
        self._ensure_alive(state, cpu=cpu)
        state["started_at"] = time.time()  # the run's budget starts after any restart
        if self.evidence_path:
            write_json(self.evidence_path, state)
        if not cpu:
            self.set_gpu(gpu)
        shell = self.cpu_shell if cpu else self.shell
        assert shell is not None
        res = shell.execute(sql, timeout)
        if res.status == "ok":
            columns = [ColumnInfo(name, UNKNOWN_TYPE) for name in res.columns]
            out = RunResult("ok", ResultSet(columns, res.rows), elapsed=res.elapsed)
        elif res.status == "error":
            status = "timeout" if "INTERRUPT" in res.error.upper() else "error"
            out = RunResult(status, error=res.error, elapsed=res.elapsed)
        elif res.status == "timeout":
            out = RunResult("timeout", error=res.error, elapsed=res.elapsed)
        else:
            out = RunResult(
                "crash", error=res.error, elapsed=res.elapsed, exitcode=res.exitcode
            )
        if not cpu and self.shell.alive:
            self.set_gpu(False)
        return out

    def _record(
        self, phase: str, state: dict[str, Any], result: RunResult
    ) -> RunResult:
        state.update(
            status=result.status,
            elapsed=result.elapsed,
            error=result.error,
            shell_restarts_after=self.restarts,
        )
        if result.result is not None:
            state["row_count"] = result.result.row_count
        self.evidence[phase] = state
        if self.evidence_path:
            write_json(self.evidence_path, state)
        return result

    def describe(self, sql: str) -> list[ColumnInfo] | None:
        """Exact output types (CPU side); None when DESCRIBE itself fails."""
        cpu = self.current_alias in self.cpu_mirror_aliases
        self._ensure_alive(cpu=cpu)
        if not cpu:
            self.set_gpu(False)
        shell = self.cpu_shell if cpu else self.shell
        assert shell is not None
        res = shell.execute(f"DESCRIBE {sql}", timeout=120)
        if res.status != "ok":
            return None
        rows = [dict(zip(res.columns, row)) for row in res.rows]
        return [
            ColumnInfo(r["column_name"], st.parse_duckdb_type(str(r["column_type"])))
            for r in rows
        ]

    # -- settings ---------------------------------------------------------------

    def setting_supported(self, name: str) -> bool:
        rows = self.query(
            f"SELECT value FROM duckdb_settings() WHERE name = {sql_literal(name)}"
        )
        if not rows:
            return False
        self._setting_defaults.setdefault(name, rows[0]["value"])
        return True

    def _set(self, name: str, value: Any) -> None:
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", name):
            raise ValueError(f"invalid setting name: {name}")
        literal = sql_literal(value) if isinstance(value, str) else value
        self.execute(f"SET {name} = {literal}")

    def set(self, name: str, value: Any) -> None:
        self._set(name, value)
        self.active_settings[name] = value

    def restore(self, name: str) -> None:
        default = self._setting_defaults.get(name)
        self.active_settings.pop(name, None)
        if default is None:
            return
        # Settings are text in duckdb_settings(); numeric defaults round-trip as-is.
        try:
            self.execute(f"SET {name} = {int(default)}")
        except (ValueError, SessionError):
            self.execute(f"SET {name} = {sql_literal(str(default))}")

    def load_sqlsmith(self) -> bool:
        if self.sqlsmith_loaded:
            return True
        try:
            self.execute("LOAD sqlsmith")
        except SessionError:
            return False
        self.sqlsmith_loaded = True
        return True

    def sqlsmith_candidates(self, sql: str) -> list[str]:
        rows = self.query(f"SELECT sql FROM reduce_sql_statement({sql_literal(sql)})")
        return [r["sql"] for r in rows if r.get("sql")]

    # -- canary -----------------------------------------------------------------

    def check_interception(self) -> tuple[bool, str]:
        """Prove Sirius intercepts plain SQL in this shell.

        Injects a runtime GPU error via the TEST ONLY option; a query that then fails
        with the injected text went through the GPU operator. Falls back to a probe
        query that Sirius rejects at plan time when the option is unavailable.
        """
        if not self.gpu_available:
            return False, "cpu-only mode"
        if self.current_alias is None:
            return False, "no dataset attached"
        tables = self.query(
            "SELECT table_name FROM duckdb_tables() WHERE database_name = "
            f"{sql_literal(self.current_alias)} LIMIT 1"
        )
        if not tables:
            return False, "dataset has no tables"
        table = tables[0]["table_name"]
        # A base-table COUNT can become a GPU_VALUES source backed by DuckDB's
        # 16 KiB minimum collection, making the canary fail under micro-batch
        # profiles before it has tested interception. A constant still executes
        # a GPU_VALUES task and is sufficient for the injected-error check.
        probe = "SELECT 1"
        if self.setting_supported(CANARY_SETTING):
            try:
                self.set(CANARY_SETTING, "fuzz-canary")
                res = self.run(probe, gpu=True, timeout=120)
            finally:
                self.set(CANARY_SETTING, "")
                self.active_settings.pop(CANARY_SETTING, None)
            if res.status == "error" and "fuzz-canary" in res.error:
                return True, "canary injected error observed"
            return (
                False,
                f"canary not observed (status={res.status}: {res.error[:120]})",
            )
        res = self.run(f'SELECT DISTINCT "k" FROM "{table}"', gpu=True, timeout=120)
        if res.status == "error" and "GPU plan generation failed" in res.error:
            return True, "plan-time rejection observed"
        return (
            False,
            f"probe did not reach Sirius (status={res.status}: {res.error[:120]})",
        )
