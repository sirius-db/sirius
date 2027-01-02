# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""Finding dedup, repro artifacts and the run summary."""

from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import re
import shutil
import time
import tomllib
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from .classify import SEVERITY, Verdict, normalize_reason
from .artifacts import write_json
from . import query_shapes, sqltypes as st
from .config import FuzzConfig, FUZZ_DIR
from .query_gen import LONG_CHAIN_TABLES, SCALAR_AGGS_BY_KIND


@dataclass
class QueryRecord:
    worker: int
    dataset: str  # dataset file stem, e.g. "w0-d3"
    seed: int
    sql: str
    verdict: str
    reason: str = ""  # short classification text (error reason / setting name)
    detail: str = ""  # comparator detail or full error
    labels: list[str] = field(default_factory=list)
    generator_tags: list[str] = field(default_factory=list)
    reduced_sql: str | None = None
    reduced_labels: list[str] = field(default_factory=list)
    reduced_reason: str = ""  # error reason reported by the reduced query
    elapsed_cpu: float = 0.0
    elapsed_gpu: float = 0.0
    variant: dict[str, Any] | None = None
    diffs: list[str] = field(default_factory=list)
    reduction_steps: int = 0
    comparison: str = "multiset"
    phase_seconds: dict[str, float] = field(default_factory=dict)
    reduced_comparison: str = "multiset"  # mode the reducer accepted reduced_sql under
    evidence: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    baseline_compared: bool = False


@dataclass
class KnownIssue:
    pattern: str  # regex over the finding's reason and detail text
    issue: str
    note: str = ""
    verdicts: list[str] = field(default_factory=list)
    sql_pattern: str = ""  # optional regex over the (reduced) query; both must match

    def matches(self, rec: QueryRecord) -> bool:
        if self.verdicts and rec.verdict not in self.verdicts:
            return False
        flags = re.IGNORECASE | re.MULTILINE
        if re.search(self.pattern, rec.reason + "\n" + rec.detail, flags) is None:
            return False
        if self.sql_pattern:
            return (
                re.search(self.sql_pattern, rec.reduced_sql or rec.sql, flags)
                is not None
            )
        return True

    def check(self) -> None:
        """Raise ValueError for a pattern that would fail at the first finding."""
        for field_name in ("pattern", "sql_pattern"):
            pattern = getattr(self, field_name)
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"known issue {self.issue}: invalid {field_name} {pattern!r}: {exc}"
                ) from None


def load_known_issues(path: pathlib.Path | None) -> list[KnownIssue]:
    if path is None or not path.exists():
        return []
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    out = []
    for item in data.get("issue", []):
        if "pattern" not in item or "issue" not in item:
            raise ValueError(f"known issue entry needs pattern and issue: {item}")
        known = KnownIssue(
            item["pattern"],
            item["issue"],
            item.get("note", ""),
            list(item.get("verdicts", [])),
            item.get("sql_pattern", ""),
        )
        known.check()
        out.append(known)
    return out


EXTRA_REPRODUCERS = 5  # further query/dataset pairs kept under more/ per finding


def signature(rec: QueryRecord) -> str:
    """Group errors by reason; keep each distinct mismatch or timeout input apart."""
    v = rec.verdict
    if v in (
        Verdict.MISMATCH,
        Verdict.VARIANT_MISMATCH,
        Verdict.TIMEOUT,
    ):
        variant = json.dumps(rec.variant, sort_keys=True) if rec.variant else ""
        key = f"{v}|{rec.dataset}|{rec.comparison}|{variant}|{rec.sql}"
    elif v in (
        Verdict.PLAN_FALLBACK,
        Verdict.RUNTIME_FALLBACK,
        Verdict.GPU_ERROR,
        Verdict.GPU_INTERNAL_ERROR,
        Verdict.GPU_OOM,
    ):
        key = f"{v}|{normalize_reason(rec.reason)}"
    elif v == Verdict.CRASH and ("SIG" in rec.reason or "terminate" in rec.reason):
        key = f"{v}|{normalize_reason(rec.reason)}"
    else:
        key = f"{v}|{','.join(rec.reduced_labels or rec.labels)}"
    return key


def short_hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:8]


class Report:
    def __init__(
        self,
        run_dir: pathlib.Path,
        config: FuzzConfig,
        known_issues: list[KnownIssue],
        seed: int,
        mode: str = "correctness",
        prior_signatures: set[str] | None = None,
    ):
        self.run_dir = run_dir
        self.cfg = config
        self.known = known_issues
        self.seed = seed
        self.mode = mode
        self.prior_signatures = prior_signatures or set()
        self.workers = 1
        self.counts: collections.Counter[str] = collections.Counter()
        self.cpu_error_reasons: collections.Counter[str] = collections.Counter()
        self.findings: dict[str, dict[str, Any]] = {}
        self.feature_stats: collections.Counter[str] = collections.Counter()
        self.accounting: collections.Counter[str] = collections.Counter()
        self.accounting_by_worker: dict[int, collections.Counter[str]] = {}
        self.accounting_by_dataset: dict[str, collections.Counter[str]] = {}
        self.coverage: dict[str, collections.Counter[str]] = {}
        self.known_by_feature: collections.Counter[str] = collections.Counter()
        self.loss_queries: collections.Counter[str] = collections.Counter()
        self.loss_seconds: collections.Counter[str] = collections.Counter()
        self.started = time.time()
        self.queries = 0
        self.generated = 0
        self.compared = 0
        self.status = "complete"
        self.stop_reason = "budget completed"
        self.worker_context: dict[int, dict[str, Any]] = {}
        self.harness_errors: list[dict[str, Any]] = (
            []
        )  # worker stops that were not findings
        self._environment: dict[str, Any] | None = None
        self._runtime: dict[str, dict[str, Any]] = {}
        self.record_paths: dict[tuple[str, str], pathlib.Path] = {}
        self.record_signatures: dict[tuple[str, str], str] = {}
        self.datasets = 0
        (run_dir / "findings").mkdir(parents=True, exist_ok=True)
        (run_dir / "datasets").mkdir(parents=True, exist_ok=True)
        self.log_path = run_dir / "queries.jsonl"
        self._log = open(self.log_path, "a", encoding="utf-8")

    # -- ingestion -------------------------------------------------------------

    def _record_query(self, rec: QueryRecord, observed: Verdict) -> None:
        self.queries += 1
        self.counts[rec.verdict] += 1
        if rec.baseline_compared:
            self.compared += 1
        else:
            bucket = rec.verdict
            self.loss_queries[bucket] += 1
            self.loss_seconds[bucket] += rec.elapsed_cpu + rec.elapsed_gpu
        self.add_accounting(rec.phase_seconds, rec.worker, rec.dataset)
        for tag in set(rec.generator_tags):
            self.coverage.setdefault(tag, collections.Counter())[observed.value] += 1
            if rec.verdict == Verdict.KNOWN_ISSUE:
                self.known_by_feature[tag] += 1
        if observed == Verdict.CPU_ERROR:
            self.cpu_error_reasons[normalize_reason(rec.reason)] += 1
        self._log.write(json.dumps(asdict(rec), default=str) + "\n")
        self._log.flush()

    def add(self, rec: QueryRecord, *, reduction: bool = False) -> str | None:
        """Save findings from any execution, but budget only generated queries."""
        observed = verdict = Verdict(rec.verdict)
        reason = rec.reason
        issue = None
        for ki in self.known:
            if verdict.is_finding() and ki.matches(rec):
                issue = ki.issue
                rec.reason = f"{ki.issue}: {rec.reason}"
                rec.verdict = Verdict.KNOWN_ISSUE.value
                verdict = Verdict.KNOWN_ISSUE
                break
        if not reduction:
            self._record_query(rec, observed)
        if not verdict.is_finding() and verdict != Verdict.KNOWN_ISSUE:
            return None
        # Signed as observed, so distinct issues or reasons with the same labels stay apart.
        sig = signature(replace(rec, verdict=observed.value, reason=reason))
        self.record_signatures[(rec.dataset, rec.sql)] = sig
        if sig in self.findings:
            entry = self.findings[sig]
            entry["count"] += 1
            entry["gpu_seconds"] += rec.elapsed_gpu
            if entry["count"] <= EXTRA_REPRODUCERS + 1:
                self._write_more(entry["name"], entry["count"], rec)
            return None
        name = f"{len(self.findings):03d}-{rec.verdict}-{short_hash(sig)}"
        self.findings[sig] = {
            "name": name,
            "count": 1,
            "verdict": rec.verdict,
            "observed": observed.value,  # the verdict before a known issue claimed it
            "issue": issue,
            "reason": reason,
            "detail": rec.detail,
            "diffs": list(rec.diffs[:3]),
            "worker": rec.worker,
            "sql": rec.sql,
            "labels": rec.labels,
            "reduced_sql": None,
            "reduced_labels": [],
            "reduced_reason": "",
            "gpu_seconds": rec.elapsed_gpu,  # over every query with this signature
        }
        self._write_finding(name, rec, sig)
        return name

    def add_feature_stats(self, stats: dict[str, int]) -> None:
        self.feature_stats.update(stats)

    def add_accounting(
        self, stats: dict[str, float], worker: int, dataset: str | None
    ) -> None:
        self.accounting.update(stats)
        self.accounting_by_worker.setdefault(worker, collections.Counter()).update(
            stats
        )
        if dataset:
            self.accounting_by_dataset.setdefault(
                dataset, collections.Counter()
            ).update(stats)

    def dataset_path(self, stem: str) -> pathlib.Path:
        return self.run_dir / "datasets" / f"{stem}.sql"

    # -- artifacts -------------------------------------------------------------

    def _write_finding(self, name: str, rec: QueryRecord, sig: str) -> None:
        d = self.run_dir / "findings" / name
        d.mkdir(parents=True, exist_ok=True)
        self.record_paths[(rec.dataset, rec.sql)] = d
        (d / "query.sql").write_text(rec.sql.rstrip() + ";\n")
        if rec.reduced_sql:
            (d / "reduced.sql").write_text(rec.reduced_sql.rstrip() + ";\n")
        ds_src = self.dataset_path(rec.dataset)
        if ds_src.exists():
            shutil.copy(ds_src, d / "dataset.sql")
        (d / "config.toml").write_text(self.cfg.to_toml())
        context = self.worker_context.get(rec.worker, {})
        yaml = context.get("sirius_config")
        if yaml and pathlib.Path(yaml).exists():
            shutil.copy(yaml, d / "sirius.yaml")
        stderr = context.get("stderr")
        if (
            rec.verdict in (Verdict.CRASH.value, Verdict.TIMEOUT.value)
            and stderr
            and pathlib.Path(stderr).exists()
        ):
            shutil.copy(stderr, d / "worker.stderr")
        meta = asdict(rec)
        meta.update(
            {
                "signature": sig,
                "run_seed": self.seed,
                "config_hash": self.cfg.config_hash(),
                "bundle_version": 2,
                "execution": {
                    "cpu_only": context.get("cpu_only"),
                    "sirius_config_required": bool(yaml),
                },
                "environment": self._environment_json(),
                "runtime": self._runtime_json(context.get("runtime")),
            }
        )
        write_json(d / "meta.json", meta)
        self._write_finding_md(d, name, rec)

    def _write_more(self, finding: str, count: int, rec: QueryRecord) -> None:
        """A further query with the same signature: just its SQL and data."""
        d = self.run_dir / "findings" / finding / "more" / f"{count:03d}"
        d.mkdir(parents=True, exist_ok=True)
        self.record_paths[(rec.dataset, rec.sql)] = d
        (d / "query.sql").write_text(rec.sql.rstrip() + ";\n")
        ds_src = self.dataset_path(rec.dataset)
        if ds_src.exists():
            shutil.copy(ds_src, d / "dataset.sql")

    def _environment_json(self) -> dict[str, Any]:
        if self._environment is None:
            path = self.run_dir / "environment.json"
            self._environment = json.loads(path.read_text()) if path.exists() else {}
        return self._environment

    def _runtime_json(self, path: str | None) -> dict[str, Any]:
        if not path:
            return {}
        if path not in self._runtime:
            p = pathlib.Path(path)
            self._runtime[path] = json.loads(p.read_text()) if p.exists() else {}
        return self._runtime[path]

    @staticmethod
    def _write_finding_md(d: pathlib.Path, name: str, rec: QueryRecord) -> None:
        """The one file to read: what happened, the query, how to replay."""
        lines = [
            f"# {name}",
            "",
            f"- verdict: `{rec.verdict}`",
            f"- reason: {rec.reason}",
        ]
        if rec.variant:
            lines.append(f"- setting variant: `{rec.variant}`")
        lines.append(f"- comparison: {rec.comparison}; dataset: {rec.dataset}")
        if rec.reduced_sql:
            lines += [
                "",
                f"## Query (reduced in {rec.reduction_steps} steps; original in query.sql)",
                "",
                "```sql",
                rec.reduced_sql.rstrip().rstrip(";") + ";",
                "```",
            ]
            if rec.reduced_reason and rec.reduced_reason != rec.reason:
                lines.append(f"\nReduced query's reason: {rec.reduced_reason}")
            if rec.reduced_comparison != rec.comparison:
                lines.append(f"\nReduced query compares as {rec.reduced_comparison}.")
        else:
            lines += [
                "",
                "## Query",
                "",
                "```sql",
                rec.sql.rstrip().rstrip(";") + ";",
                "```",
            ]
        if rec.detail or rec.diffs:
            lines += ["", "## What differed", ""]
            if rec.detail:
                lines.append(rec.detail)
            lines += [f"- {line}" for line in rec.diffs]
        lines += [
            "",
            "## Replay",
            "",
            "```sh",
            f"pixi run fuzz replay {d.resolve()}",
            "```",
            "",
            "Replay restores config.toml, sirius.yaml and the recorded setting variant, writes a new",
            "directory and leaves this one unchanged. `--original` replays query.sql instead of",
            "reduced.sql; `--extension` tests another build. If this directory was copied, use its",
            "new path. `fuzz recheck <run-dir>` replays every finding of the run at once.",
            "",
            "## Files",
            "",
            "query.sql and dataset.sql are the original inputs; reduced.sql and reduction.json exist",
            "when reduction made progress; meta.json holds the full record, provenance and session",
            "settings; worker.stderr is kept for crashes and hangs; more/<n>/ holds further",
            "query/dataset pairs with the same signature.",
            "",
        ]
        (d / "FINDING.md").write_text("\n".join(lines))

    def add_reduction(self, rec: QueryRecord) -> None:
        d = self.record_paths.get((rec.dataset, rec.sql))
        if d is None or not rec.reduced_sql:
            return
        (d / "reduced.sql").write_text(rec.reduced_sql.rstrip() + ";\n")
        write_json(
            d / "reduction.json",
            {
                "sql": rec.reduced_sql,
                "reason": rec.reduced_reason,
                "steps": rec.reduction_steps,
                "comparison": rec.reduced_comparison,
                "variant": rec.variant,
                "note": "Original evidence retained in meta.json; reduced SQL requires a fresh replay.",
            },
        )
        if (d / "FINDING.md").exists():
            self._write_finding_md(d, d.name, rec)
        # The summary shows the smallest reproducer seen for the signature.
        entry = self.findings.get(
            self.record_signatures.get((rec.dataset, rec.sql), "")
        )
        if entry is not None and (
            entry["reduced_sql"] is None
            or len(rec.reduced_sql) < len(entry["reduced_sql"])
        ):
            entry.update(
                reduced_sql=rec.reduced_sql,
                reduced_labels=rec.reduced_labels,
                reduced_reason=rec.reduced_reason,
            )

    @staticmethod
    def gaps(findings: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        """Gap findings grouped by the reason their smallest reproducer reports.

        ``runtime`` fallbacks first, ordered by the GPU time they threw away
        (the checks worth moving to plan time), then ``plan`` rejections by
        count. Reduction narrows an "Unsupported <expression>" rejection to the
        function Sirius cannot translate, so findings around the same function
        share a group. Known issues stay in their table, tagged with the issue.
        """
        groups: dict[str, dict[str, dict[str, Any]]] = {"runtime": {}, "plan": {}}
        for f in findings:
            observed = Verdict(f.get("observed", f["verdict"]))
            if not observed.is_gap():
                continue
            kind = "runtime" if observed == Verdict.RUNTIME_FALLBACK else "plan"
            reduced = f["reduced_sql"] is not None
            reason = f["reduced_reason"] or f["reason"]
            sql = f["reduced_sql"] or f["sql"]
            labels = f["reduced_labels"] or f["labels"]
            key = normalize_reason(reason)
            group = groups[kind].setdefault(
                key,
                {
                    "verdict": observed.value,
                    "key": key,
                    "reason": reason,
                    "count": 0,
                    "gpu_seconds": 0.0,
                    "sql": sql,
                    "labels": labels,
                    "reduced": reduced,
                    "findings": [],
                    "issues": [],
                },
            )
            group["count"] += f["count"]
            group["gpu_seconds"] += f.get("gpu_seconds", 0.0)
            group["findings"].append(f["name"])
            if f.get("issue") and f["issue"] not in group["issues"]:
                group["issues"].append(f["issue"])
            if (reduced, -len(sql)) > (group["reduced"], -len(group["sql"])):
                group.update(reason=reason, sql=sql, labels=labels, reduced=reduced)
        return {
            "runtime": sorted(
                groups["runtime"].values(),
                key=lambda g: (-g["gpu_seconds"], -g["count"], g["key"]),
            ),
            "plan": sorted(
                groups["plan"].values(), key=lambda g: (-g["count"], g["key"])
            ),
        }

    def finish(self) -> dict[str, Any]:
        self._log.close()
        elapsed = time.time() - self.started
        for worker in range(self.workers):
            stats = self.accounting_by_worker.setdefault(worker, collections.Counter())
            stats["idle_and_unattributed"] = max(0.0, elapsed - sum(stats.values()))
        self.accounting["idle_and_unattributed"] = sum(
            stats["idle_and_unattributed"]
            for stats in self.accounting_by_worker.values()
        )
        ordered = sorted(
            self.findings.values(),
            key=lambda f: (
                (
                    SEVERITY.index(Verdict(f["verdict"]))
                    if Verdict(f["verdict"]) in SEVERITY
                    else 99
                ),
                -f["count"],
            ),
        )
        summary = {
            "status": self.status,
            "stop_reason": self.stop_reason,
            "mode": self.mode,
            "seed": self.seed,
            "config_hash": self.cfg.config_hash(),
            "config_path": self.cfg.source_path,
            "elapsed_seconds": round(elapsed, 1),
            "queries": self.queries,
            "datasets": self.datasets,
            "harness_errors": self.harness_errors,
            "counts": dict(self.counts),
            "findings": ordered,
            "signatures": {
                "total": len(ordered),
                "known": sum(
                    f["issue"] is not None
                    or f["name"].rsplit("-", 1)[-1] in self.prior_signatures
                    for f in ordered
                ),
                "new": sum(
                    f["issue"] is None
                    and f["name"].rsplit("-", 1)[-1] not in self.prior_signatures
                    for f in ordered
                ),
            },
            "gaps": self.gaps(ordered),
            "cpu_error_reasons": self.cpu_error_reasons.most_common(20),
            "feature_stats": dict(sorted(self.feature_stats.items())),
            "accounting": {k: round(v, 3) for k, v in sorted(self.accounting.items())},
            "accounting_by_worker": {
                str(w): {k: round(v, 3) for k, v in sorted(stats.items())}
                for w, stats in sorted(self.accounting_by_worker.items())
            },
            "accounting_by_dataset": {
                stem: {k: round(v, 3) for k, v in sorted(stats.items())}
                for stem, stats in sorted(self.accounting_by_dataset.items())
            },
            "coverage": {
                tag: {
                    "queries": sum(counts.values()),
                    "verdicts": dict(counts),
                    "known_issues": self.known_by_feature[tag],
                }
                for tag, counts in sorted(self.coverage.items())
            },
            "budget": {
                "generated": self.generated,
                "compared": self.compared,
                "lost_queries": {
                    **self.loss_queries,
                    "interrupted": max(0, self.generated - self.queries),
                },
                "lost_seconds": {
                    **{k: round(v, 3) for k, v in self.loss_seconds.items()},
                    "interrupted": 0,
                },
            },
        }
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, default=str)
        )
        text = self.render_summary(summary)
        (self.run_dir / "summary.txt").write_text(text)
        return summary

    def render_summary(self, summary: dict[str, Any]) -> str:
        lines = [
            f"siriusfuzz run: {self.run_dir}",
            f"status={summary.get('status', 'unknown')}: {summary.get('stop_reason', '')}",
            f"mode={summary.get('mode', 'correctness')} seed={summary['seed']} config={summary['config_hash']} "
            f"queries={summary['queries']} datasets={summary['datasets']} elapsed={summary['elapsed_seconds']}s",
            "",
            "verdict counts:",
        ]
        for k, v in sorted(summary["counts"].items(), key=lambda kv: -kv[1]):
            lines.append(f"  {k:20s} {v}")
        gaps = summary.get("gaps") or {}
        runtime, plan = gaps.get("runtime", []), gaps.get("plan", [])

        def names(g: dict[str, Any]) -> str:
            more = len(g["findings"]) - 3
            return (
                "findings: "
                + ", ".join(g["findings"][:3])
                + (f" (+{more})" if more > 0 else "")
            )

        def reasons(groups: list[dict[str, Any]]) -> str:
            return f"{len(groups)} reason" + ("" if len(groups) == 1 else "s")

        def known(g: dict[str, Any]) -> str:
            return f"   known: {', '.join(g['issues'])}" if g.get("issues") else ""

        def one_line(sql: str) -> str:
            return " ".join(sql.split())[:220]

        # Findings first: a crash or a wrong answer outranks any gap, in either mode.
        # Gaps, known or not, are in the tables below.
        findings = [
            f
            for f in summary["findings"]
            if not Verdict(f.get("observed", f["verdict"])).is_gap()
        ]
        lines.append("")
        lines.append(
            f"findings ({len(findings)} unique); smallest query that reproduces:"
        )
        for f in findings:
            reason = f"{f['issue']}: {f['reason']}" if f.get("issue") else f["reason"]
            lines.append(
                f"  [{f['verdict']}] x{f['count']:<4d} {f['name']}  {reason[:100]}"
            )
            lines.append(f"      {one_line(f.get('reduced_sql') or f.get('sql', ''))}")
            labels = f.get("reduced_labels") or f.get("labels") or []
            if labels:
                lines.append(f"      features: {', '.join(labels)}")
            for diff in f.get("diffs", [])[:2]:
                lines.append(f"      {diff[:160]}")
        if runtime:
            seconds = sum(g["gpu_seconds"] for g in runtime)
            lines.append("")
            lines.append(
                f"runtime fallbacks ({reasons(runtime)}, "
                f"{sum(g['count'] for g in runtime)} queries, {seconds:.1f}s of GPU work "
                "thrown away); smallest query that passes the planner and still fails:"
            )
            for g in runtime:
                lines.append(
                    f"  x{g['count']:<4d} {g['gpu_seconds']:6.1f}s  {g['reason'][:110]}"
                    + known(g)
                )
                lines.append(f"      {one_line(g['sql'])}")
                lines.append(f"      features: {', '.join(g['labels'])}   {names(g)}")
        if plan:
            lines.append("")
            lines.append(
                f"plan-time fallbacks ({reasons(plan)}, "
                f"{sum(g['count'] for g in plan)} queries):"
            )
            for g in plan:
                shown = g["reason"] if g["reduced"] else g["key"]
                lines.append(
                    f"  x{g['count']:<4d} {shown[:110]}{known(g)}   {names(g)}"
                )
                if g["reduced"]:
                    lines.append(f"      {one_line(g['sql'])}")
                    lines.append(f"      features: {', '.join(g['labels'])}")
        if summary["cpu_error_reasons"]:
            lines.append("")
            lines.append("skipped (CPU error) reasons, top 20:")
            for reason, n in summary["cpu_error_reasons"]:
                lines.append(f"  {n:5d}  {reason}")
        never = [
            f for f in _CLAIMED_FEATURES(self.cfg) if self.feature_stats.get(f, 0) == 0
        ]
        lines.append("")
        lines.append(f"features emitted: {len(summary['feature_stats'])} distinct")
        if never and summary["queries"] >= 100:
            lines.append("WARNING enabled features never emitted: " + ", ".join(never))
        lines.extend(["", "worker time accounting (seconds; summed across workers):"])
        for name, seconds in summary["accounting"].items():
            lines.append(f"  {name:24s} {seconds:9.2f}")
        lines.append("per worker (CPU/GPU/load/other seconds):")
        for worker, stats in summary["accounting_by_worker"].items():
            lines.append(
                f"  w{worker}: " + ", ".join(f"{k}={v:.2f}" for k, v in stats.items())
            )
        lines.append("per dataset (CPU/GPU/load/other seconds):")
        for stem, stats in summary["accounting_by_dataset"].items():
            lines.append(
                f"  {stem}: " + ", ".join(f"{k}={v:.2f}" for k, v in stats.items())
            )
        lines.extend(["", "budget and yield:"])
        budget = summary["budget"]
        lines.append(f"  generated={budget['generated']} compared={budget['compared']}")
        for name, n in sorted(budget["lost_queries"].items()):
            lines.append(
                f"  {name:24s} {n:6d} queries {budget['lost_seconds'][name]:9.2f}s"
            )
        sigs = summary["signatures"]
        lines.append(
            f"  signatures: {sigs['total']} total, {sigs['known']} known, {sigs['new']} new"
        )
        lines.extend(["", "coverage (queries, per 1000, OK/fallback/other %):"])
        for tag in _CLAIMED_FEATURES(self.cfg):
            entry = summary["coverage"].get(tag, {"queries": 0, "verdicts": {}})
            n = entry["queries"]
            verdicts = entry["verdicts"]
            fallback = sum(
                verdicts.get(k, 0) for k in ("plan_fallback", "runtime_fallback")
            )
            other = n - verdicts.get("ok", 0) - fallback
            denom = n or 1
            lines.append(
                f"  {tag:36s} {n:6d} {1000*n/max(summary['queries'],1):7.2f} "
                f"{100*verdicts.get('ok',0)/denom:5.1f}/"
                f"{100*fallback/denom:5.1f}/{100*other/denom:5.1f}"
            )
        return "\n".join(lines) + "\n"


def _claimed_joins(cfg: FuzzConfig) -> list[str]:
    f = cfg.features
    joins = f.joins
    if joins.max_tables < 2:
        return []
    types = set(joins.types)
    if f.full_join:
        types.add("full")
    if f.cross_join:
        types.add("cross")

    min_rows = cfg.data.rows[0]
    bounded_derived = (
        f.complexity.query > 0 and f.subqueries.max_depth > 0 and f.can_limit
    )
    # A forced first self join consumes a slot and both inputs count toward
    # the next Cartesian bound. A bounded derived start bypasses that choice.
    forced_self = "inner" in types and joins.self_join and joins.self_join_share == 1
    inputs = 3 if forced_self else 2
    pair_fits = bounded_derived or (
        joins.max_tables >= inputs and min_rows**inputs <= joins.cartesian_max_rows
    )
    large = cfg.data.large
    fact_pair_fits = (
        large.fraction > 0
        and joins.max_tables >= inputs
        and large.fact_rows[0] ** 2 * (min_rows if forced_self else 1)
        <= joins.cartesian_max_rows
    )
    if not (pair_fits or fact_pair_fits):
        types.discard("cross")

    claimed = [f"join:{jt}" for jt in sorted(types)]
    inner = "inner" in types
    if inner and joins.any_join and joins.any_join_share > 0 and pair_fits:
        claimed.append("join:any")
    if inner and joins.self_join and joins.self_join_share > 0:
        claimed.append("join:self")
    if inner and joins.grouped_inputs and "count_star" in f.aggregates.functions:
        claimed.append("join:grouped_inputs")
    if types - {"cross"} and joins.expression_keys:
        claimed.append("join:expression_keys")
    if types & {"inner", "left", "right", "full"} and joins.on_filters:
        claimed.append("join:on_filters")
    if joins.max_tables >= LONG_CHAIN_TABLES and (
        types & {"semi", "anti"}
        or (
            types & {"inner", "left", "right"}
            and LONG_CHAIN_TABLES * min_rows <= joins.chain_max_rows
        )
    ):
        claimed.append("join:long_chain")
    if joins.max_tables >= 3 and joins.star_share > 0 and types - {"cross"}:
        claimed.append("join:star")
    return claimed


def _CLAIMED_FEATURES(cfg: FuzzConfig) -> list[str]:
    """Feature counters that must be non-zero for a run of any length, given the config."""
    f = cfg.features
    targeted = query_shapes.enabled(f)
    if f.targeted_query_share == 1 and targeted:
        return targeted
    claimed = ["where", *targeted]
    # SELECT expressions and predicates start at depth one.
    compound = f.complexity.scalar > 0 and f.complexity.max_expr_depth > 1
    sq = f.subqueries
    nested = sq.max_depth >= 1
    cte = f.cte.materialized and f.complexity.query > 0
    set_ops = f.complexity.query > 0 and not (cte and f.complexity.query >= 1)
    ordinary_aggs = set(f.aggregates.functions) - query_shapes.TEMPLATE_AGGS
    if ordinary_aggs:
        claimed += ["group_by", "ungrouped_aggregate"]
    if f.aggregates.filter and ordinary_aggs - {"first"}:
        claimed.append("agg:filter")
    claimed.extend(_claimed_joins(cfg))
    if f.grouping_sets and ordinary_aggs:
        claimed.append("grouping_sets")
    if f.order_by.enabled:
        claimed.append("order_by")
    if f.can_limit:
        claimed.append("limit")
    if cte:
        claimed.append("cte")
    for op, on in (
        ("UNION ALL", f.set_ops.union_all),
        ("UNION", f.set_ops.union),
        ("EXCEPT", f.set_ops.except_),
        ("EXCEPT ALL", f.set_ops.except_),
        ("INTERSECT", f.set_ops.intersect),
        ("INTERSECT ALL", f.set_ops.intersect),
    ):
        if on and (
            set_ops or (op == "UNION ALL" and "join:repeated_equal" in targeted)
        ):
            claimed.append(f"setop:{op}")
    if nested and sq.exists and (sq.correlated or sq.uncorrelated_exists):
        claimed.append("subquery:exists")
        claimed.append("subquery:not_exists")
    if nested and sq.in_:
        claimed.append("subquery:in")
        claimed.append("subquery:not_in")
    if (
        compound
        and nested
        and sq.scalar
        and (sq.correlated or sq.uncorrelated_scalar)
        and any(
            ordinary_aggs.intersection(options)
            for options in SCALAR_AGGS_BY_KIND.values()
        )
    ):
        claimed.append("subquery:scalar")
    if f.window_functions:
        claimed.append("window")
    if f.distinct:
        claimed.append("distinct")
    # Grouping keys, joins and window arguments can bypass _compound.
    sf = f.scalar_functions
    window_args = f.window_functions and sf.window_args
    other_paths = {
        "upper": ordinary_aggs
        or window_args
        or (
            f.joins.max_tables >= 2 and (f.joins.expression_keys or sf.join_neighbours)
        ),
        "round": (ordinary_aggs and f.float_exact_keys) or window_args,
        "date_arith": False,
    }
    for name, independent in other_paths.items():
        if name in sf.enabled and (
            independent or (compound and sf.weights.get(name, 1) > 0)
        ):
            claimed.append(f"func:{name}")
    if (
        f.expressions.case
        and f.expressions.simple_case
        and f.complexity.max_expr_depth > 1
    ):
        claimed.append("expr:simple_case")
    for name in (
        "integer_to_varchar",
        "decimal_to_integer",
        "integer_to_decimal",
        "decimal_to_double",
        "date_timestamp",
        "try_cast",
    ):
        if compound and f.casts.enabled and getattr(f.casts, name):
            claimed.append(f"cast_boundary:{name}")
    if f.aggregates.expression_args:
        if "sum" in f.aggregates.functions:
            claimed.append("agg:expression:sum_case")
        if "count" in f.aggregates.functions:
            claimed.append("agg:expression:count_case")
        if {"min", "max"} & set(f.aggregates.functions):
            claimed.append("agg:expression:cast_minmax")
    if f.aggregates.hugeint_sum and "sum" in f.aggregates.functions:
        claimed.append("agg:hugeint_sum")
    accepted_widths = {
        "DECIMAL(9,2)",
        "DECIMAL(9,9)",
        "DECIMAL(12,2)",
        "DECIMAL(18,0)",
        "DECIMAL(18,4)",
        "DECIMAL(18,18)",
    }
    column_types = st.types_from_names(f.types, cfg.types.decimal_widths)
    for typ in dict.fromkeys(column_types):
        if typ.name in accepted_widths:
            claimed.append(f"type:decimal_{typ.precision}_{typ.scale}")
    if cfg.data.strings.charset == "utf8" and cfg.data.strings.max_len >= 2:
        claimed.append("type:varchar_utf8")
    if cfg.data.strings.max_len > 40:
        claimed.append("type:varchar_long_below_limit")
    if cfg.data.null_density_extremes:
        claimed += ["data:all_null_column", "data:no_null_column"]
    if cfg.types.array:
        claimed.append("type:array_projection")
    return claimed


def default_known_issues_path(cfg: FuzzConfig) -> pathlib.Path | None:
    if not cfg.oracle.known_issues:
        return None
    p = pathlib.Path(cfg.oracle.known_issues)
    if p.is_absolute():
        return p
    if cfg.source_path:
        candidate = pathlib.Path(cfg.source_path).resolve().parent / p
        if candidate.exists():
            return candidate
    return FUZZ_DIR / p
