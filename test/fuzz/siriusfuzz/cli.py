# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""Command line entry point: ``python -m siriusfuzz <command>``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import random
import sys
import time
import shutil
import tempfile
import math
import datetime as dt

from .artifacts import provenance, sql_literal, write_json
from .dataset_variants import dataset_sql, for_dataset
from .probe import execute_probe
from . import __version__
from .classify import Verdict
from .config import (
    FEATURE_SETS,
    FUZZ_DIR,
    MODES,
    REPO_ROOT,
    FuzzConfig,
    load_config,
    resolve_repo_path,
)
from .report import (
    Report,
    _CLAIMED_FEATURES,
    default_known_issues_path,
    load_known_issues,
)
from .runner import Evaluator, Orchestrator, OrchestratorOptions
from .schema_gen import DataGenerator
from .session import (
    Session,
    SessionError,
    check_shell,
    discover_sirius_yaml,
    find_shell,
    single_select,
)

SELFTEST_DEFAULT_OVERRIDES = (
    "data.rows=[8,16]",
    "features.joins.max_tables=2",
    "features.subqueries.max_depth=1",
)
DEFAULT_DURATION_SECONDS = 600.0  # a run given neither --duration nor --queries
DOCTOR_TIMEOUT_SECONDS = 120.0


def cli_path(text: str, what: str) -> pathlib.Path:
    """Resolve a path from the command line: from the current directory first, then
    from the repository root, so repo-relative paths work from any directory."""
    given = pathlib.Path(text).expanduser()
    bases = [pathlib.Path.cwd()]
    if REPO_ROOT != bases[0]:
        bases.append(REPO_ROOT)
    for base in bases:
        candidate = base / given  # keep the path as typed; no symlink resolution
        if candidate.exists():
            return candidate
    raise ValueError(
        f"{what} not found: {given} (looked in {' and '.join(map(str, bases))})"
    )


def parse_duration(text: str | None) -> float | None:
    if text is None:
        return None
    t = text.strip().lower()
    if not t:
        raise ValueError("duration must not be empty")
    mult = 1.0
    if t.endswith("ms"):
        return float(t[:-2]) / 1000
    if t[-1] in "smh":
        mult = {"s": 1, "m": 60, "h": 3600}[t[-1]]
        t = t[:-1]
    return float(t) * mult


def _common_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--config",
        default=None,
        help="TOML configuration (default: config/default.toml)",
    )
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config key, e.g. features.window_functions=true",
    )


def _mode_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--mode",
        choices=MODES,
        default="correctness",
        help="correctness (default): fuzz the configuration's enabled features, where any "
        "fallback is a finding. gaps: find the queries Sirius accepts at plan time and "
        "hands to the CPU at runtime; setting variants are skipped, each runtime fallback "
        "is reduced to the smallest query that passes the planner and still fails, and "
        "plan-time rejections are listed by reason without reduction",
    )
    p.add_argument(
        "--features",
        choices=FEATURE_SETS,
        default=None,
        help="configured: generate only what the configuration's flags enable; all: also "
        "turn on every feature the configuration keeps off for lack of GPU support. "
        "Default: configured in correctness mode, all in gaps mode. --set applies after",
    )


def _common_engine_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--shell",
        help="DuckDB shell to drive (default: $SIRIUSFUZZ_SHELL, then the configuration's "
        "sirius-duckdb/build/release/duckdb, then duckdb on PATH)",
    )
    p.add_argument(
        "--extension",
        help="loadable sirius.duckdb_extension, for a shell without Sirius built in "
        "(default: the configuration's path when it exists)",
    )
    p.add_argument(
        "--sirius-config",
        action="append",
        default=None,
        help="Sirius YAML config; repeat to round-robin across workers",
    )
    p.add_argument(
        "--cpu-only",
        action="store_true",
        help="run without Sirius; compare CPU against CPU (harness self-check)",
    )


@dataclasses.dataclass
class Engine:
    """What a session runs on: the DuckDB shell, Sirius, and its YAML."""

    shell: str
    extension: str | None  # LOADed only when the shell has no Sirius built in
    cpu_only: bool
    configs: list[str]
    extension_explicit: bool = False  # --extension given: a built-in Sirius is an error


def _load(args: argparse.Namespace) -> FuzzConfig:
    path = cli_path(args.config, "configuration") if args.config else None
    return load_config(
        path,
        args.set,
        getattr(args, "mode", "correctness"),
        getattr(args, "features", None),
    )


def _engine(args: argparse.Namespace, cfg: FuzzConfig) -> Engine:
    explicit = str(cli_path(args.shell, "DuckDB shell")) if args.shell else None
    shell = find_shell(explicit, cfg.sirius.shell)
    check_shell(shell)
    if args.cpu_only:
        return Engine(shell, None, True, [])
    extension: str | None = None
    explicit_extension = bool(args.extension)
    if args.extension:
        extension = str(cli_path(args.extension, "extension"))
    elif resolve_repo_path(cfg.sirius.extension).is_file():
        extension = str(resolve_repo_path(cfg.sirius.extension))
    if args.sirius_config:
        resolved = [str(cli_path(c, "Sirius config")) for c in args.sirius_config]
    else:
        resolved = []
        for c in cfg.sirius.configs:
            p = resolve_repo_path(c)
            if not p.exists():
                raise ValueError(f"Sirius config not found: {p}")
            resolved.append(str(p))
        if not resolved:
            ambient, source = discover_sirius_yaml()
            if ambient:
                print(
                    f"Using the Sirius YAML from {source}: {ambient} (copied into the run)",
                    file=sys.stderr,
                )
                resolved = [ambient]
    return Engine(shell, extension, False, resolved, explicit_extension)


def _make_run_dir(out: str | None, seed: int) -> pathlib.Path:
    base = pathlib.Path(out) if out else FUZZ_DIR / "out"
    base.mkdir(parents=True, exist_ok=True)
    return pathlib.Path(
        tempfile.mkdtemp(
            prefix=f"run-{time.strftime('%Y%m%d-%H%M%S')}-seed{seed}-", dir=base
        )
    ).resolve()


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _load(args)
    validate_limits(args)
    engine = _engine(args, cfg)
    seed = (
        args.seed
        if args.seed is not None
        else random.SystemRandom().randrange(1, 2**31)
    )
    run_dir = _make_run_dir(args.out, seed)
    (run_dir / "config.toml").write_text(cfg.to_toml())
    engine.configs = snapshot_configs(run_dir, engine.configs)
    write_json(run_dir / "environment.json", provenance(engine.shell, engine.extension))
    write_json(
        run_dir / "invocation.json",
        {k: v for k, v in vars(args).items() if k != "func"},
    )
    if not getattr(args, "no_doctor", False):
        print("Readiness check (skip with --no-doctor):", flush=True)
        result = run_doctor(engine, run_dir / "doctor", DOCTOR_TIMEOUT_SECONDS)
        if result["status"] != "ok":
            return 130 if result["status"] == "cancelled" else 2
    known = load_known_issues(default_known_issues_path(cfg))
    prior = set()
    if args.prior_signatures:
        prior = {
            line.strip().lower()
            for line in pathlib.Path(args.prior_signatures).read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }
    report = Report(run_dir, cfg, known, seed, mode=args.mode, prior_signatures=prior)
    opts = OrchestratorOptions(
        workers=args.workers,
        duration=parse_duration(args.duration),
        max_queries=args.queries,
        shell=engine.shell,
        extension=engine.extension,
        extension_explicit=engine.extension_explicit,
        cpu_only=engine.cpu_only,
        sirius_configs=engine.configs,
        reduce=not args.no_reduce,
        quiet=args.quiet,
        max_respawns=args.max_respawns,
        mode=args.mode,
    )
    if opts.duration is None and opts.max_queries is None:
        opts.duration = DEFAULT_DURATION_SECONDS
        budget = (
            f"{DEFAULT_DURATION_SECONDS / 60:g}m (default; set --duration or --queries)"
        )
    elif opts.duration is not None and opts.max_queries is not None:
        budget = f"{args.duration} or {opts.max_queries} queries, whichever comes first"
    elif opts.duration is not None:
        budget = args.duration
    else:
        budget = f"{opts.max_queries} queries"
    print(
        f"siriusfuzz {__version__}: mode={args.mode} features="
        f"{args.features or ('all' if args.mode == 'gaps' else 'configured')} "
        f"config={cfg.config_hash()} seed={seed} "
        f"workers={opts.workers} budget={budget} "
        f"{'cpu-only ' if engine.cpu_only else ''}{engine.shell} -> {run_dir}",
        file=sys.stderr,
    )
    summary = Orchestrator(cfg, report, seed, opts).run()
    env = json.loads((run_dir / "environment.json").read_text())
    history = run_dir.parent / "yield.jsonl"
    yield_row = {
        "date": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "engine_revision": env.get("checkout", {}).get("revision"),
        "configuration": pathlib.Path(cfg.source_path).name,
        "config_hash": summary["config_hash"],
        "mode": args.mode,
        "status": summary["status"],
        "budget": summary["budget"],
        "accounting": summary["accounting"],
        "signatures": summary["signatures"],
    }
    compared = summary["budget"]["compared"]
    yield_row["new_signatures_per_1000_compared"] = (
        1000 * yield_row["signatures"]["new"] / compared if compared else None
    )
    with history.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(yield_row, sort_keys=True) + "\n")
    print(report.render_summary(summary))
    if summary["findings"]:
        first = run_dir / "findings" / summary["findings"][0]["name"]
        print(
            f"Findings: {run_dir / 'findings'}\n"
            f"Replay one with: pixi run fuzz replay {first}"
        )
    # Gaps are the expected output of a gaps run, not a failure of it.
    findings = [
        f
        for f in summary["findings"]
        if f["verdict"] != Verdict.KNOWN_ISSUE.value
        and not (args.mode == "gaps" and Verdict(f["verdict"]).is_gap())
    ]
    if summary["status"] == "cancelled":
        return 130
    if summary["status"] != "complete":
        return 2
    if args.fail_on_findings and findings:
        return 1
    return 0


def snapshot_configs(work: pathlib.Path, paths: list[str]) -> list[str]:
    saved = []
    for index, source in enumerate(paths):
        dest = work / f"sirius-{index}.yaml"
        shutil.copy(source, dest)
        saved.append(str(dest))
    return saved


def validate_limits(args: argparse.Namespace) -> None:
    for name in ("workers", "queries", "timeout"):
        value = getattr(args, name, None)
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"--{name} must be positive and finite")
    duration = getattr(args, "duration", None)
    if duration is not None and (
        not math.isfinite(parse_duration(duration)) or parse_duration(duration) <= 0
    ):
        raise ValueError("--duration must be positive and finite")
    if getattr(args, "max_respawns", 0) < 0:
        raise ValueError("--max-respawns must be nonnegative")


def run_doctor(engine: Engine, work: pathlib.Path, timeout: float) -> dict:
    """Readiness checks; prints one line per check."""
    work.mkdir(parents=True, exist_ok=True)
    configs = snapshot_configs(work, engine.configs)
    write_json(work / "environment.json", provenance(engine.shell, engine.extension))
    result = execute_probe(
        {
            "operation": "doctor",
            "shell": engine.shell,
            "extension": engine.extension,
            "extension_explicit": engine.extension_explicit,
            "cpu_only": engine.cpu_only,
            "sirius_config": configs[0] if configs else None,
            "timeout": timeout,
        },
        work,
    )
    if result["status"] == "ok":
        for check in result["checks"]:
            print(f"PASS  {check}")
        print(
            "PASS  GPU interception and execution verified"
            if result["gpu_verified"]
            else "PASS  CPU-only checks; GPU readiness was not tested"
        )
    else:
        print(
            f"FAIL  {result['status']}: {result.get('error', result.get('exitcode', ''))}"
        )
        print(
            f"Check stderr.log, shell.stderr and outcome.json in {work}. Build Sirius "
            "with pixi run make (it produces the shell and loadable extension under "
            "sirius-duckdb/build/release). Check the GPU and "
            "the selected Sirius YAML if initialization failed."
        )
    return result


def cmd_doctor(args: argparse.Namespace) -> int:
    validate_limits(args)
    cfg = _load(args)
    engine = _engine(args, cfg)
    work = _make_run_dir(args.out, 0)
    (work / "config.toml").write_text(cfg.to_toml())
    print(f"PASS  TOML configuration and output directory: {work}", flush=True)
    print(f"PASS  DuckDB shell {engine.shell}", flush=True)
    result = run_doctor(engine, work, args.timeout)
    if result["status"] == "ok":
        print(
            "Ready to fuzz."
            if result["gpu_verified"]
            else "Ready for CPU-only selftest."
        )
        return 0
    return 130 if result["status"] == "cancelled" else 2


def replay(args: argparse.Namespace, target: pathlib.Path, work: pathlib.Path) -> dict:
    """Replay one finding directory or SQL file into ``work``; returns the outcome.

    A finding directory restores its own configuration, Sirius YAML, comparison
    mode and recorded setting variant. ``args`` may be updated with values the
    bundle recorded (cpu-only, YAML), so pass a copy when replaying several
    bundles.
    """
    bundle = target if target.is_dir() else None
    meta = {}
    if bundle:
        for required in ("query.sql", "dataset.sql", "config.toml", "meta.json"):
            if not (bundle / required).is_file():
                raise ValueError(f"incomplete reproducer: missing {required}")
        meta = json.loads((bundle / "meta.json").read_text())
        config_path = (
            cli_path(args.config, "configuration")
            if args.config
            else bundle / "config.toml"
        )
        query = bundle / (
            "query.sql"
            if args.original or not (bundle / "reduced.sql").exists()
            else "reduced.sql"
        )
        if args.sirius_config is None:
            if (bundle / "sirius.yaml").exists():
                args.sirius_config = [str(bundle / "sirius.yaml")]
            elif (
                not (args.cpu_only or meta.get("execution", {}).get("cpu_only"))
                and meta.get("execution", {}).get("sirius_config_required") is not False
            ):
                raise ValueError(
                    "incomplete reproducer: missing saved Sirius YAML; supply --sirius-config explicitly"
                )
        args.cpu_only = args.cpu_only or meta.get("execution", {}).get(
            "cpu_only", False
        )
    else:
        config_path = cli_path(args.config, "configuration") if args.config else None
        query = target
    cfg = load_config(config_path, args.set)
    engine = _engine(args, cfg)
    dataset = (
        pathlib.Path(args.dataset).resolve()
        if args.dataset
        else (bundle / "dataset.sql" if bundle else None)
    )
    if dataset is None and args.dataset_seed is None:
        raise ValueError(
            "SQL-file replay needs --dataset or an explicit --dataset-seed"
        )
    if not query.is_file() or (dataset is not None and not dataset.is_file()):
        raise ValueError("incomplete reproducer: query or dataset file missing")
    work.mkdir(parents=True, exist_ok=True)
    configs = snapshot_configs(work, engine.configs)
    (work / "config.toml").write_text(cfg.to_toml())
    shutil.copy(query, work / "query.sql")
    if dataset is not None:
        shutil.copy(dataset, work / "dataset.sql")
    else:
        ds = DataGenerator(cfg, random.Random(args.dataset_seed)).generate(
            args.dataset_seed
        )
        (work / "dataset.sql").write_text(dataset_sql(ds, for_dataset(cfg.data, ds)))
    environment = provenance(engine.shell, engine.extension)
    write_json(work / "environment.json", environment)
    original_environment = meta.get("environment") or {}
    if (
        original_environment.get("extension")
        and environment.get("extension")
        and original_environment["extension"]["sha256"]
        != environment["extension"]["sha256"]
    ):
        print(
            "NOTE extension differs from the original finding; this attempt records the new binary.",
            file=sys.stderr,
        )
    comparison = meta.get("comparison", "multiset")
    if bundle and query.name == "reduced.sql" and (bundle / "reduction.json").exists():
        reduction = json.loads((bundle / "reduction.json").read_text())
        comparison = reduction.get("comparison", "multiset")
    if args.ordered:
        comparison = "ordered"
    write_json(
        work / "replay.json",
        {
            "source": str(target),
            "source_metadata": meta,
            "selected_query": str(query),
            "original_environment": original_environment,
            "overrides": {k: v for k, v in vars(args).items() if k != "func"},
        },
    )
    baseline_settings = meta.get("runtime", {}).get("session_settings") or {}
    # A tlp_mismatch only shows in its partition queries, which a SQL-only
    # replay cannot regenerate; rerun the saved ones against the saved query.
    saved_tlp = meta.get("tlp") or {}
    replay_tlp = None
    if meta.get("verdict") == Verdict.TLP_MISMATCH.value:
        parts = saved_tlp.get("partition_sql")
        if (
            query.name == "reduced.sql"
            or not isinstance(parts, list)
            or len(parts) != 3
            or not all(isinstance(sql, str) and single_select(sql) for sql in parts)
            or not saved_tlp.get("predicate")
        ):
            raise ValueError(
                "TLP replay requires the original query and three saved partition queries"
            )
        if engine.cpu_only and not meta.get("execution", {}).get("cpu_only"):
            raise ValueError(
                "replaying a GPU partition mismatch requires GPU execution"
            )
        replay_tlp = {"predicate": saved_tlp["predicate"], "partition_sql": parts}
    result = execute_probe(
        {
            "operation": "replay",
            "shell": engine.shell,
            "extension": engine.extension,
            "extension_explicit": engine.extension_explicit,
            "cpu_only": engine.cpu_only,
            "sirius_config": configs[0] if configs else None,
            "query": str(work / "query.sql"),
            "dataset": str(work / "dataset.sql"),
            "config": str(work / "config.toml"),
            "variant": meta.get("variant"),
            "comparison": comparison,
            "tlp": replay_tlp,
            "session_settings": baseline_settings,
            "timeout": args.timeout,
        },
        work,
    )
    replay_meta = result.get(
        "record",
        {"verdict": result["status"], "context": result.get("last_operation", {})},
    )
    replay_meta.update(
        {
            "comparison": comparison,
            "variant": meta.get("variant"),
            "execution": {
                "cpu_only": engine.cpu_only,
                "sirius_config_required": bool(configs),
            },
        }
    )
    write_json(work / "meta.json", replay_meta)
    if configs:
        shutil.copy(configs[0], work / "sirius.yaml")
    return result


def replay_verdict(result: dict) -> str:
    """The verdict a replay produced, or the probe status when it did not run."""
    return result.get("record", {}).get("verdict", result["status"])


def cmd_replay(args: argparse.Namespace) -> int:
    validate_limits(args)
    target = pathlib.Path(args.target).resolve()
    work = _make_run_dir(args.out, 0)
    print(f"Replay evidence: {work}", flush=True)
    result = replay(args, target, work)
    record = result.get("record", {})
    print(
        f"verdict: {replay_verdict(result)}"
        + (f"  reason: {record['reason']}" if record.get("reason") else "")
        + (f"  error: {result['error']}" if result.get("error") else "")
    )
    for line in record.get("diffs", [])[:10]:
        print(f"  {line}")
    print(f"Full outcome: {work / 'outcome.json'}")
    if result["status"] != "ok":
        return 2
    return 0 if replay_verdict(result) == Verdict.OK.value else 1


def cmd_recheck(args: argparse.Namespace) -> int:
    """Replay every finding of a run against the current build; print old and new verdicts."""
    validate_limits(args)
    run_dir = pathlib.Path(args.run_dir).resolve()
    findings_dir = run_dir / "findings"
    bundles = (
        sorted(p for p in findings_dir.iterdir() if p.is_dir())
        if findings_dir.is_dir()
        else []
    )
    if not bundles:
        raise ValueError(f"no findings under {run_dir}")
    work = _make_run_dir(args.out, 0)
    print(f"Recheck of {len(bundles)} findings from {run_dir}; evidence in {work}\n")
    print(f"  {'finding':<40} {'recorded':>18}    {'now':<18} reason")
    rows = []
    for bundle in bundles:
        meta_path = bundle / "meta.json"
        before = (
            json.loads(meta_path.read_text()).get("verdict", "?")
            if meta_path.exists()
            else "?"
        )
        attempt = argparse.Namespace(**vars(args))
        try:
            result = replay(attempt, bundle, work / bundle.name)
        except (
            Exception
        ) as exc:  # noqa: BLE001 - one bad bundle must not end the recheck
            result = {"status": "error", "error": str(exc)}
        after = replay_verdict(result)
        reason = result.get("record", {}).get("reason") or result.get("error") or ""
        rows.append(
            {
                "finding": bundle.name,
                "recorded": before,
                "now": after,
                "reason": reason,
                "evidence": str(work / bundle.name),
            }
        )
        print(
            f"  {bundle.name:<40} {before:>18} -> {after:<18} {reason[:60]}", flush=True
        )
    cleared = sum(r["now"] == Verdict.OK.value for r in rows)
    write_json(
        work / "recheck.json",
        {
            "run": str(run_dir),
            "cleared": cleared,
            "findings": rows,
        },
    )
    print(
        f"\n{cleared} of {len(rows)} findings no longer reproduce; details in {work / 'recheck.json'}"
    )
    return 0 if cleared == len(rows) else 1


def cmd_coverage_check(args: argparse.Namespace) -> int:
    run_dir = cli_path(args.run_dir, "run directory")
    summary = json.loads((run_dir / "summary.json").read_text())
    cfg = load_config(run_dir / "config.toml")
    queries = summary["queries"]
    if queries <= 0 or summary["status"] != "complete":
        print("coverage-check: run is empty or incomplete", file=sys.stderr)
        return 2
    missing = []
    for tag in _CLAIMED_FEATURES(cfg):
        count = summary.get("coverage", {}).get(tag, {}).get("queries", 0)
        per_1000 = 1000 * count / queries
        if count == 0 or per_1000 < args.min_per_1000:
            missing.append((tag, count, per_1000))
    for tag, count, rate in missing:
        print(f"LOW {tag}: {count}/{queries} ({rate:.2f} per 1000)")
    print(
        f"coverage-check: {len(_CLAIMED_FEATURES(cfg))-len(missing)} claimed features pass; "
        f"{len(missing)} below {args.min_per_1000:g} per 1000"
    )
    return 1 if missing else 0


def cmd_corpus(args: argparse.Namespace) -> int:
    cfg = _load(args)
    cfg.variants.per_query = 0
    cfg.oracle.tlp_share = 0
    engine = _engine(args, cfg)
    corpus_dir = cli_path(args.corpus_dir, "corpus directory")
    files = sorted(corpus_dir.glob("*.sql"))
    if not files:
        raise ValueError(f"no corpus SQL files in {corpus_dir}")
    rows = []
    with tempfile.TemporaryDirectory(prefix="siriusfuzz-corpus-") as temp:
        for index, path in enumerate(files):
            source = "\n".join(
                line
                for line in path.read_text().splitlines()
                if not line.lstrip().startswith("--")
            )
            statements = [s.strip() for s in source.split(";") if s.strip()]
            if len(statements) < 2:
                raise ValueError(f"{path}: expected setup statements and one query")
            db_dir = pathlib.Path(temp) / f"case-{index}"
            db_dir.mkdir()
            session = Session(
                engine.shell,
                engine.extension,
                engine.configs[0] if engine.configs else None,
                db_dir,
                0,
                cpu_only=engine.cpu_only,
                extension_explicit=engine.extension_explicit,
            )
            try:
                session.open()
                db_path = db_dir / "case.duckdb"
                session.execute(f"ATTACH {sql_literal(str(db_path))} AS corpus")
                session.attached["corpus"] = db_path
                session.use("corpus")
                for setup in statements[:-1]:
                    session.execute(setup)
                session.execute("CHECKPOINT")
                if session.gpu_available:
                    ok, why = session.check_interception()
                    if not ok:
                        raise SessionError(f"GPU interception check failed: {why}")
                rec = Evaluator(cfg, session, lambda _: None).evaluate(
                    None, statements[-1], 0, path.stem, 0
                )
                verdict = rec.verdict
                if engine.cpu_only:
                    status = (
                        "CPU check passed" if verdict == "ok" else "CPU check failed"
                    )
                elif verdict == "ok":
                    status = "now matches"
                elif verdict in ("mismatch", "variant_mismatch", "tlp_mismatch"):
                    status = "still differs"
                elif verdict in ("plan_fallback", "runtime_fallback"):
                    status = "declined"
                else:
                    status = "error"
                detail = rec.reason or rec.detail
            except Exception as exc:
                status, verdict, detail = "error", "setup_error", str(exc)
            finally:
                session.close()
            row = {
                "file": path.name,
                "status": status,
                "verdict": verdict,
                "detail": detail,
            }
            rows.append(row)
            print(f"{path.name}: {status} ({verdict}) {detail[:120]}")
    if args.out:
        write_json(pathlib.Path(args.out), rows)
    expected = "CPU check passed" if engine.cpu_only else "still differs"
    return 0 if all(r["status"] == expected for r in rows) else 1


def cmd_show_config(args: argparse.Namespace) -> int:
    cfg = _load(args)
    print(cfg.to_toml())
    print(f"# mode: {args.mode}")
    print(
        f"# features: {args.features or ('all' if args.mode == 'gaps' else 'configured')}"
    )
    print(f"# config hash: {cfg.config_hash()}")
    return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    """CPU-vs-CPU run: proves the generator, comparator, reducer and report work without a GPU."""
    # A developer smoke should exercise the harness without materializing millions of rows.
    # Explicit --set values come last so callers can still choose a larger workload.
    args.set = [*SELFTEST_DEFAULT_OVERRIDES, *args.set]
    args.cpu_only = True
    args.extension = None
    args.sirius_config = None
    args.no_reduce = False
    args.quiet = True
    args.fail_on_findings = True
    args.duration = None
    args.max_respawns = 0
    if args.queries is None:
        args.queries = 150
    if args.seed is None:
        args.seed = 20260922
    rc = cmd_run(args)
    print("selftest " + ("PASSED" if rc == 0 else "FAILED"))
    return rc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="siriusfuzz", description="Generative differential fuzzer for Sirius"
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="generate, run and compare queries")
    _common_config_args(run)
    _mode_arg(run)
    _common_engine_args(run)
    run.add_argument("--seed", type=int)
    run.add_argument(
        "--duration",
        help="time budget, e.g. 30m, 2h, 90s (default 10m when --queries is not given either)",
    )
    run.add_argument(
        "--queries",
        type=int,
        help="total query budget; with --duration too, whichever is reached first stops the run",
    )
    run.add_argument(
        "--no-doctor",
        action="store_true",
        help="skip the readiness check (the doctor command) that run performs first",
    )
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--out", help=f"output root (default {FUZZ_DIR / 'out'})")
    run.add_argument(
        "--prior-signatures", help="file with earlier eight-character signature hashes"
    )
    run.add_argument("--no-reduce", action="store_true")
    run.add_argument(
        "--max-respawns",
        type=int,
        default=200,
        help="worker restarts after crashes/hangs before giving up",
    )
    run.add_argument("--quiet", action="store_true")
    run.add_argument(
        "--fail-on-findings",
        action="store_true",
        help="exit 1 when any non-known finding was recorded",
    )
    run.set_defaults(func=cmd_run)

    doctor = sub.add_parser(
        "doctor", help="check configuration, module, extension and GPU readiness"
    )
    _common_config_args(doctor)
    _common_engine_args(doctor)
    doctor.add_argument("--out")
    doctor.add_argument(
        "--timeout",
        type=float,
        default=120,
        help="deadline for each step of the check (seconds)",
    )
    doctor.set_defaults(func=cmd_doctor)

    rp = sub.add_parser("replay", help="re-run one finding directory or .sql file")
    _common_config_args(rp)
    _common_engine_args(rp)
    rp.add_argument("target")
    rp.add_argument(
        "--dataset", help="dataset.sql to load (default: the finding's dataset.sql)"
    )
    rp.add_argument("--dataset-seed", type=int)
    rp.add_argument(
        "--original",
        action="store_true",
        help="replay query.sql instead of reduced.sql",
    )
    rp.add_argument("--out")
    rp.add_argument(
        "--timeout",
        type=float,
        default=180,
        help="deadline for the replayed query (seconds)",
    )
    rp.add_argument(
        "--ordered",
        action="store_true",
        help="compare ordered rows for a custom SQL file with deterministic ordering",
    )
    rp.set_defaults(func=cmd_replay)

    rc = sub.add_parser(
        "recheck",
        help="replay every finding of a run against the current build and compare verdicts",
    )
    _common_config_args(rc)
    _common_engine_args(rc)
    rc.add_argument("run_dir", help="a run directory with a findings/ subdirectory")
    rc.add_argument(
        "--original",
        action="store_true",
        help="replay each finding's query.sql instead of its reduced.sql",
    )
    rc.add_argument("--out")
    rc.add_argument(
        "--timeout",
        type=float,
        default=180,
        help="deadline for each replayed query (seconds)",
    )
    rc.set_defaults(func=cmd_recheck, dataset=None, dataset_seed=None, ordered=False)

    cov = sub.add_parser(
        "coverage-check", help="check claimed-feature emissions in a completed run"
    )
    cov.add_argument("run_dir")
    cov.add_argument("--min-per-1000", type=float, default=1.0)
    cov.set_defaults(func=cmd_coverage_check)

    corpus = sub.add_parser(
        "corpus", help="compare saved SQL reproducers on CPU and strict GPU"
    )
    _common_config_args(corpus)
    _common_engine_args(corpus)
    corpus.add_argument("--corpus-dir", default=str(FUZZ_DIR / "corpus"))
    corpus.add_argument("--out", help="write per-file JSON results")
    corpus.set_defaults(func=cmd_corpus)

    sc = sub.add_parser("show-config", help="print the effective configuration")
    _common_config_args(sc)
    _mode_arg(sc)
    sc.set_defaults(func=cmd_show_config)

    stp = sub.add_parser("selftest", help="CPU-only harness check (no GPU needed)")
    _common_config_args(stp)
    _mode_arg(stp)
    stp.add_argument(
        "--shell", help="DuckDB shell to drive (any DuckDB CLI works here)"
    )
    stp.add_argument("--seed", type=int)
    stp.add_argument("--queries", type=int)
    stp.add_argument("--workers", type=int, default=1)
    stp.add_argument("--out")
    stp.set_defaults(func=cmd_selftest)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except (ValueError, OSError, ImportError, SessionError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
