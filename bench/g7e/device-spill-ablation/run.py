# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""SF10k cold spilling ablation; the 32 GiB no-proactive/raw case is a gate."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
GUIDE = HERE.parent / "guide-26b5caba"
BASE = GUIDE.parent / "results/guide-ktls-20261123/configs/balanced-cold.yaml"
PIN = "26b5caba3e2c96290fdc63d4cf40ac42572eaab8"
QUERIES = list(range(1, 23))
CONDITIONS = (
    ("no-proactive-no-compression", False, False),
    ("proactive-no-compression", True, False),
    ("proactive-compression", True, True),
)


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cases():
    return [
        dict(
            name=f"gpu{budget}GiB/{name}" if budget != "all" else f"gpu-all/{name}",
            budget_gib=budget,
            usage_limit_bytes=budget * 1024**3 if budget != "all" else None,
            proactive=proactive,
            spill_compression=compression,
            monitor_period="10ms" if proactive else "0ms",
        )
        for budget in (32, 64, "all")
        for name, proactive, compression in CONDITIONS
    ]


def config_text(case):
    text = BASE.read_text()
    if case["budget_gib"] != "all":
        text, count = re.subn(
            r"(?m)^(\s*)usage_limit_fraction: 0\.85$",
            rf"\g<1>usage_limit_bytes: {case['usage_limit_bytes']}",
            text,
        )
        if count != 1:
            raise ValueError("Review the changed baseline GPU usage limit")
    text, count = re.subn(
        r"(?m)^(    downgrade:\n      num_threads: 2)$",
        rf"\g<1>\n      monitor_period: {case['monitor_period']}",
        text,
    )
    if count != 1:
        raise ValueError("Review the changed baseline downgrade executor")
    text, count = re.subn(
        r"(?m)^(\s*enable_spill_compression:) true$",
        rf"\g<1> {str(case['spill_compression']).lower()}",
        text,
    )
    if count != 1:
        raise ValueError("Review the changed baseline spill-compression setting")
    return text


def query_timed_out(row):
    record = row.get("worker_record") or {}
    event = record.get("last_event") or {}
    return bool(
        row["status"] != "success"
        and row["runtime_s"] is None
        and record.get("timed_out")
        and event.get("event") == "query_begin"
        and event.get("phase") == "measurement"
    )


def claim_scratch(path, owner):
    """Only a fresh, empty directory can become disposable benchmark scratch."""
    path = path.resolve(strict=True)
    if any(path.iterdir()):
        raise ValueError(
            "Cache-OFF reruns require an empty NVMe spill directory; preserve existing files first"
        )
    marker = path / ".ablation-owner"
    marker.write_text(str(owner))
    return path, path.stat().st_ino, str(owner)


def clear_scratch(claim):
    path, inode, owner = claim
    if (
        path.is_symlink()
        or path.stat().st_ino != inode
        or (path / ".ablation-owner").read_text() != owner
    ):
        raise ValueError("Owned scratch directory changed")
    files = [p for p in path.iterdir() if p.name != ".ablation-owner"]
    if any(
        p.is_symlink()
        or not p.is_file()
        or p.stat().st_uid != os.getuid()
        or not re.fullmatch(r"batch_[A-Za-z0-9]+\.cucascade", p.name)
        for p in files
    ):
        raise ValueError("Unexpected file in owned scratch; refusing cleanup")
    result = dict(files=len(files), bytes=sum(p.stat().st_size for p in files))
    for p in files:
        p.unlink()
    return result


def query_oom_evidence(record, worker=None):
    """Recognize a terminal engine retry-exhaustion OOM, never setup/answer errors."""
    event = record.get("last_event") or {}
    if (
        record.get("exit_code") != 1
        or record.get("timed_out")
        or record.get("query_timeout_s") != 1800
        or event.get("event") != "query_error"
        or event.get("phase") != "measurement"
        or record.get("selected") != [event.get("query")]
        or not record.get("kernel_tls", {}).get("correct")
    ):
        return False
    worker = Path(worker or record["directory"])
    import yaml

    try:
        original = yaml.safe_load((worker / "source-config.yaml").read_text())
        effective = yaml.safe_load((worker / "effective-config.yaml").read_text())
        telemetry = effective["sirius"].pop("telemetry")
        captures = list(worker.glob("benchmark/*/config.yml"))
        if len(captures) != 1:
            return False
        captured = yaml.safe_load(captures[0].read_text())
        if (
            captured["sirius"].pop("telemetry") != telemetry
            or captured != original
            or effective != original
        ):
            return False
        if telemetry != dict(
            enable_quent=True, output_directory=str(Path(record["directory"]) / "quent")
        ):
            return False
        journal = [
            json.loads(x) for x in (worker / "events.jsonl").read_text().splitlines()
        ]
        policies = [x for x in journal if x.get("event") == "duckdb_cache_policy"]
        begins = [x for x in journal if x.get("event") == "query_begin"]
        stdout = (worker / "stdout.log").read_text(errors="replace")
        return bool(
            len(policies) == len(begins) == 1
            and policies[0].get("enable_external_file_cache") is False
            and begins[0].get("gpu") is True
            and begins[0].get("query") == event.get("query")
            and not any(x.get("event") == "query_end" for x in journal)
            and sha(worker / "source-config.yaml") == record.get("source_config_sha256")
            and "SET enable_duckdb_fallback = false"
            in record.get("environment", {}).get("SIRIUS_PRE_SQL", "")
            and "Underlying GPU error: GPU pipeline task exceeded maximum retry limit (100)"
            in stdout
            and "OOM at operator" in stdout
        )
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        return False


def query_selection(planned, after_all_q9=False):
    if after_all_q9 and planned != cases()[6:9]:
        raise ValueError("Q10 continuation requires exactly the all-budget trio")
    return {
        c["name"]: list(range(10, 23)) if after_all_q9 and i == 0 else QUERIES
        for i, c in enumerate(planned)
    }


def totals(records, state, selected=QUERIES, query_timeout_s=600):
    successful = [row for row in records if row["status"] == "success"]
    available = math.fsum(row["runtime_s"] for row in successful)
    complete = len(successful) == len(selected) and not any(
        row["status"] != "success" for row in records
    )
    timeouts = [r for r in records if query_timed_out(r)]
    ooms = [r for r in records if r.get("query_oom")]
    oom_complete = (
        len(records) == len(selected)
        and bool(ooms)
        and len(successful) + len(timeouts) + len(ooms) == len(selected)
    )
    bounded = len(records) == len(selected) and len(successful) + len(timeouts) == len(
        selected
    )
    lower_bound = (
        available + query_timeout_s * len(timeouts) if bounded and timeouts else None
    )
    return dict(
        status="complete" if complete else state,
        successful_queries=len(successful),
        requested_queries=len(selected),
        available_sum_s=available,
        sum_s=available if complete and selected == QUERIES else None,
        requested_sum_s=available if complete else None,
        cpu_validated=complete,
        query_timeout_s=query_timeout_s,
        timeout_queries=[r["query"] for r in timeouts],
        oom_queries=[r["query"] for r in ooms],
        requested_lower_bound_s=lower_bound,
        reported_sum_s=(
            "OOM"
            if oom_complete
            else (
                f">{lower_bound:.6f}"
                if lower_bound is not None
                else f"{available:.6f}" if complete else None
            )
        ),
    )


def scope(
    continuation, proactive_pair=False, cache_off_trio=False, cache_off_budget=32
):
    """A requested continuation cannot advance the feasibility gate or matrix."""
    if cache_off_trio:
        return [c for c in cases() if c["budget_gib"] == cache_off_budget], QUERIES
    if proactive_pair:
        return cases()[1:3], QUERIES
    return (cases()[:1], list(range(10, 23))) if continuation else (cases(), QUERIES)


def verify_previous(previous, identity, fixed, references, objects, manifest):
    """Require the original failed gate, identical inputs and the same engine."""
    proof = json.loads((previous / "provenance.json").read_text())
    first = cases()[0]
    if proof["source_commit"] != PIN or proof["ec2"] != identity:
        raise ValueError(
            "Continuation must use the same pinned engine and EC2 instance"
        )
    by_name = lambda hashes: {Path(p).name: value for p, value in hashes.items()}
    if by_name(proof["fixed_sha256"]) != by_name(fixed):
        raise ValueError("Engine, baseline or harness differs from the original run")
    if proof["reference_sha256"] != references:
        raise ValueError("CPU references differ from the original run")
    if (
        json.loads((previous / "input-inventory.json").read_text()) != objects
        or (previous / "dataset-manifest.json").read_bytes() != manifest
    ):
        raise ValueError("Dataset differs from the original run")
    if (previous / first["name"] / "config.yaml").read_text() != config_text(first):
        raise ValueError("Continuation config differs from the original run")
    if json.loads((previous / "summary.json").read_text())["gate_passed"]:
        raise ValueError("Expected the original failed gate")
    for q in range(1, 10):
        row = json.loads(
            (previous / first["name"] / f"q{q:02}-result.json").read_text()
        )
        if row["query"] != q or row["status"] != ("success" if q < 9 else "failed"):
            raise ValueError("Expected Q1–Q8 success and Q9 failure")
    return dict(
        output=str(previous), provenance_sha256=sha(previous / "provenance.json")
    )


def verify_all_q9_failure(previous, identity, fixed, references, objects, manifest):
    """Resume only the observed all-budget Q9 engine OOM, without rerunning Q1–Q9."""
    proof = json.loads((previous / "provenance.json").read_text())
    summary = json.loads((previous / "summary.json").read_text())
    by_name = lambda hashes: {Path(p).name: h for p, h in hashes.items()}
    if (
        proof["source_commit"] != PIN
        or proof["ec2"] != identity
        or proof["execution_mode"] != "all_cache_off_trio"
        or proof["query_timeout_s"] != 1800
        or proof["enable_external_file_cache"] is not False
        or by_name(proof["fixed_sha256"]) != by_name(fixed)
        or proof["reference_sha256"] != references
        or json.loads((previous / "input-inventory.json").read_text()) != objects
        or (previous / "dataset-manifest.json").read_bytes() != manifest
    ):
        raise ValueError(
            "Failed all-budget run has different source, controls or inputs"
        )
    if len(summary["cases"]) != 3 or any(
        c["status"] not in ("not_started", "skipped_after_failure")
        for c in summary["cases"][1:]
    ):
        raise ValueError("Expected only Q1–Q9 of the first all-budget case")
    hashes = {}
    for case in cases()[6:9]:
        folder = previous / case["name"]
        if (folder / "config.yaml").read_text() != config_text(case):
            raise ValueError("Continuation config differs from original all-budget run")
        files = sorted(folder.glob("q??-result.json"))
        expected = list(range(1, 10)) if case == cases()[6] else []
        if [json.loads(f.read_text())["query"] for f in files] != expected:
            raise ValueError("Unexpected prior query selection")
        for f in files:
            row = json.loads(f.read_text())
            record = row["worker_record"]
            if record["source_config_sha256"] != sha(folder / "config.yaml"):
                raise ValueError("Prior worker config fingerprint differs")
            if row["query"] < 9:
                if not (
                    row["status"] == "success"
                    and row["answer"]["correct"]
                    and row["gpu"]["correct"]
                    and row["config_and_quent"]
                    and row["enable_external_file_cache"] is False
                ):
                    raise ValueError("Prior successful query lacks validation")
            elif not (
                row["status"] == "failed"
                and row["runtime_s"] is None
                and query_oom_evidence(record)
            ):
                raise ValueError(
                    "Q9 did not fail with the expected terminal engine OOM"
                )
            hashes[str(f.relative_to(previous))] = sha(f)
    return dict(
        output=str(previous),
        provenance_sha256=sha(previous / "provenance.json"),
        result_sha256=hashes,
        completed_queries=list(range(1, 9)),
        engine_oom_queries=[9],
        skipped_queries=list(range(1, 10)),
    )


def run_matrix(planned, execute, publish, continue_after_failure=False):
    """Gate later cases unless an explicit experiment permits completed failures."""
    successful = True
    for index, case in enumerate(planned):
        if not execute(case):
            publish(index, "failed")
            successful = False
            if not continue_after_failure:
                return False
        else:
            publish(index, "complete")
    return successful


def dependencies():
    sys.path.insert(0, str(GUIDE))
    spec = importlib.util.spec_from_file_location(
        "g7e_guide_recipe", GUIDE / "replay.py"
    )
    guide = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guide)
    import supervisor
    import collect
    import validation
    from checks import ec2_identity, verify_s3
    from ktls_guard import snapshot

    return guide, supervisor, collect, validation, ec2_identity, verify_s3, snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--continue-after-all-q9-from", type=Path, metavar="FAILED_ALL_OUTPUT"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--continue-q10-q22-from", type=Path, metavar="PREVIOUS_OUTPUT")
    mode.add_argument("--proactive-32gib-from", type=Path, metavar="PREVIOUS_OUTPUT")
    mode.add_argument("--cache-off-32gib-from", type=Path, metavar="PREVIOUS_OUTPUT")
    mode.add_argument("--cache-off-64gib-from", type=Path, metavar="PREVIOUS_OUTPUT")
    mode.add_argument("--cache-off-all-from", type=Path, metavar="PREVIOUS_OUTPUT")
    args = parser.parse_args(argv)
    after_all_q9 = args.continue_after_all_q9_from is not None
    if after_all_q9 and args.cache_off_all_from is None:
        parser.error("--continue-after-all-q9-from requires --cache-off-all-from")
    continuation = args.continue_q10_q22_from is not None
    proactive_pair = args.proactive_32gib_from is not None
    cache_off_trio = bool(
        args.cache_off_32gib_from
        or args.cache_off_64gib_from
        or args.cache_off_all_from
    )
    cache_off_budget = (
        "all" if args.cache_off_all_from else 64 if args.cache_off_64gib_from else 32
    )
    cache_off_label = "all" if cache_off_budget == "all" else f"{cache_off_budget}gib"
    tolerate_timeouts = proactive_pair or cache_off_trio
    query_timeout_s = 1800 if cache_off_trio else 600
    previous_output = (
        args.continue_q10_q22_from
        or args.proactive_32gib_from
        or args.cache_off_32gib_from
        or args.cache_off_64gib_from
        or args.cache_off_all_from
    )
    planned, selected = scope(
        continuation, proactive_pair, cache_off_trio, cache_off_budget
    )
    execution_mode = (
        f"{cache_off_label}_cache_off_trio"
        if cache_off_trio
        else (
            "32gib_proactive_pair"
            if proactive_pair
            else "q10_q22_continuation" if continuation else "gated_matrix"
        )
    )
    if after_all_q9:
        execution_mode = "all_cache_off_after_q9"
    selection = (
        query_selection(planned, True)
        if after_all_q9
        else {c["name"]: selected for c in planned}
    )
    gated_matrix = not (continuation or tolerate_timeouts)
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    engine_commit=PIN,
                    scale_factor=10000,
                    iterations=1,
                    queries=selected,
                    queries_by_case=selection,
                    requested_measurements=sum(map(len, selection.values())),
                    execution_mode=execution_mode,
                    query_timeout_s=query_timeout_s,
                    enable_external_file_cache=False,
                    previous_output=(str(previous_output) if previous_output else None),
                    gate=planned[0],
                    cases=planned,
                    configs={c["name"]: config_text(c) for c in planned},
                ),
                indent=2,
            )
        )
        return 0

    guide, runner, collect, validation, identity_fn, verify_s3, tls = dependencies()
    import yaml

    engine = args.source_dir.resolve(strict=True)
    if (
        subprocess.check_output(
            ["git", "-C", str(engine), "rev-parse", "HEAD"], text=True
        ).strip()
        != PIN
    ):
        parser.error("Use the clean built 26b5caba engine checkout")
    subprocess.run(
        ["git", "-C", str(engine), "diff", "--exit-code", "HEAD"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    identity = identity_fn()
    if identity["instanceType"] != "g7e.8xlarge":
        parser.error("This study requires g7e.8xlarge")
    dataset = verify_s3(args.input, identity["region"])
    import boto3

    client = boto3.client("s3", region_name=identity["region"])
    objects, manifest_bytes, manifest = guide.inventory(client, args.input)
    if manifest["scale_factor"] != 10000:
        parser.error("The input must be a complete SF10000 dataset")
    tls()
    extension = (
        engine / "sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension"
    )
    native = engine / "build/release/install/lib64/libsirius.so.0.0.0"
    harness = engine / "test/tpch_performance/performance_test.py"
    queries = engine / "test/tpch_performance/queries.py"
    fixed = {str(p): sha(p) for p in (BASE, extension, native, harness, queries)}
    reference_hashes = {}
    for q in QUERIES:
        ref = args.references / f"q{q:02}"
        proof = json.loads((ref / "provenance.json").read_text())
        if (
            not proof["independent_cpu"]
            or sha(ref / "result.txt") != proof["sha256"]
            or proof["matching_sql_sha256"] != sha(queries)
        ):
            parser.error(f"Independent CPU reference mismatch for Q{q}")
        for name in ["result.txt", "provenance.json"] + (
            ["expanded-ties.txt"] if q in (3, 18) else []
        ):
            reference_hashes[str(ref / name)] = sha(ref / name)

    previous = None
    if previous_output:
        previous = verify_previous(
            previous_output.resolve(strict=True),
            identity,
            fixed,
            reference_hashes,
            objects,
            manifest_bytes,
        )
    all_q9_proof = None
    if after_all_q9:
        all_q9_proof = verify_all_q9_failure(
            args.continue_after_all_q9_from.resolve(strict=True),
            identity,
            fixed,
            reference_hashes,
            objects,
            manifest_bytes,
        )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "dataset-manifest.json").write_bytes(manifest_bytes)
    save(output / "input-inventory.json", objects)
    save(
        output / "plan.json",
        dict(
            engine_commit=PIN,
            scale_factor=10000,
            iterations=1,
            queries=selected,
            execution_mode=execution_mode,
            previous=previous,
            continuation_from=all_q9_proof,
            queries_by_case=selection,
            requested_measurements=sum(map(len, selection.values())),
            continue_after_query_failure=continuation,
            continue_after_query_timeout=tolerate_timeouts,
            cases=planned,
            query_timeout_s=query_timeout_s,
            enable_external_file_cache=False,
            setup_timeout_s=1800,
            gate=planned[0]["name"],
        ),
    )
    save(
        output / "provenance.json",
        dict(
            source_commit=PIN,
            execution_mode=execution_mode,
            query_timeout_s=query_timeout_s,
            enable_external_file_cache=False,
            previous=previous,
            continuation_from=all_q9_proof,
            queries_by_case=selection,
            requested_measurements=sum(map(len, selection.values())),
            ec2=identity,
            dataset=dataset,
            fixed_sha256=fixed,
            reference_sha256=reference_hashes,
            runner_sha256={
                str(p.relative_to(HERE.parents[2])): sha(p)
                for directory in (HERE, GUIDE, HERE.parents[1] / "common")
                for p in directory.glob("*.py")
            },
            protocol="one fresh engine and drop_caches=3 per query; one iteration; no warmup",
            base_config=yaml.safe_load(BASE.read_text()),
        ),
    )
    configs = {}
    for case in planned:
        dest = output / case["name"]
        dest.mkdir(parents=True)
        config = dest / "config.yaml"
        config.write_text(config_text(case))
        configs[case["name"]] = config
    runner.ENGINE, runner.REGION, runner.INPUT = engine, identity["region"], args.input
    runner.ITERATIONS, runner.WORKER = 1, HERE / "worker.py"
    runner.QUERY_TIMEOUT_S = query_timeout_s
    sys.path.insert(0, str(engine / "test/tpch_performance"))
    import performance_test as module

    rows = {case["name"]: [] for case in planned}
    states = {case["name"]: "not_started" for case in planned}
    campaign_errors = []
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    scratch = None
    if cache_off_trio:
        runner.storage_for(next(iter(configs.values())))
        spill = yaml.safe_load(next(iter(configs.values())).read_text())["sirius"][
            "memory"
        ]["disk"]["downgrade_root_dirs"]
        scratch = claim_scratch(Path(spill), output)
        save(
            output / "owned-scratch.json",
            dict(
                path=str(scratch[0]),
                inode=scratch[1],
                owner=scratch[2],
                cleanup="new batch files only, after each exited query worker",
            ),
        )

    def publish(index=None, state=None):
        if index is not None:
            states[planned[index]["name"]] = state
        summary = [
            dict(
                **case,
                **totals(
                    rows[case["name"]],
                    states[case["name"]],
                    selection[case["name"]],
                    query_timeout_s,
                ),
            )
            for case in planned
        ]
        save(
            output / "summary.json",
            dict(
                cases=summary,
                execution_mode=execution_mode,
                queries=selected,
                queries_by_case=selection,
                requested_measurements=sum(map(len, selection.values())),
                gate_passed=gated_matrix and summary[0]["status"] == "complete",
                matrix_complete=gated_matrix
                and not campaign_errors
                and all(c["status"] == "complete" for c in summary),
                attempted_all_requested_queries=all(
                    len(rows[c["name"]]) == len(selection[c["name"]]) for c in planned
                ),
                errors=campaign_errors,
                complete=not campaign_errors
                and all(c["status"] == "complete" for c in summary),
            ),
        )
        flat = [
            dict(case=case["name"], **row)
            for case in planned
            for row in rows[case["name"]]
        ]
        with (output / "per-query.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=(
                    "case",
                    "query",
                    "status",
                    "runtime_s",
                    "reported_runtime_s",
                    "gpu_monitor_requests",
                    "host_monitor_requests",
                    "error",
                ),
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(flat)
        with (output / "totals.csv").open("w", newline="") as stream:
            fields = [
                "name",
                "budget_gib",
                "proactive",
                "spill_compression",
                "status",
                "successful_queries",
                "requested_queries",
                "sum_s",
                "requested_sum_s",
                "available_sum_s",
                "requested_lower_bound_s",
                "reported_sum_s",
            ]
            writer = csv.DictWriter(
                stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(summary)

    def execute(case):
        case_output = output / case["name"]
        config = configs[case["name"]]
        config_hash = sha(config)
        runner.ROOT = case_output
        (case_output / "session.sql").write_text(guide.recipe(10000, "cold")[1])
        runner.storage_for(config)
        states[case["name"]] = "running"
        publish()
        for q in selection[case["name"]]:
            row = dict(
                query=q,
                status="failed",
                runtime_s=None,
                gpu_monitor_requests=None,
                host_monitor_requests=None,
                error=None,
            )
            save(output / "progress.json", dict(case=case, query=q, phase="starting"))
            record = None
            try:
                if sha(BASE) != fixed[str(BASE)]:
                    raise ValueError("Baseline config changed")
                if sha(config) != config_hash:
                    raise ValueError("Ablation config changed")
                record = runner.run_worker(
                    10000,
                    "cold",
                    [q],
                    config,
                    output_root=case_output / f"worker{q:03}",
                )
                worker = Path(record["directory"])
                if record.get("query_timeout_s") != query_timeout_s:
                    raise ValueError(
                        "Worker query-timeout setting differs from the experiment plan"
                    )
                row["worker"] = str(worker)
                row["runtime_s"] = collect.timings(worker).get((q, 1))
                if record["exit_code"] or record["timed_out"]:
                    raise ValueError(
                        f"Worker exit {record['exit_code']}; timeout={record['timed_out']}"
                    )
                if not record["kernel_tls"]["correct"]:
                    raise ValueError("Native S3 kTLS verification failed")
                journal = collect.events(worker)
                policies = [
                    e for e in journal if e.get("event") == "duckdb_cache_policy"
                ]
                if (
                    len(policies) != 1
                    or policies[0].get("enable_external_file_cache") is not False
                ):
                    raise ValueError(
                        "Missing runtime proof that DuckDB external file cache is OFF"
                    )
                row["enable_external_file_cache"] = False
                if any(e.get("phase") == "warmup" for e in journal):
                    raise ValueError("Unexpected warmup")
                row["gpu"] = collect.gpu_evidence(worker, q, 1, journal)
                row["config_and_quent"] = collect.verify_config(worker, config)
                if (
                    row["runtime_s"] is None
                    or not row["gpu"]["correct"]
                    or not row["config_and_quent"]
                ):
                    raise ValueError(
                        "Missing timing, GPU, immutable-config or Quent evidence"
                    )
                logs = list(worker.glob(f"benchmark/*/sirius/q{q}/sirius.log"))
                if len(logs) != 1:
                    raise ValueError(
                        "Expected one native query log for monitor verification"
                    )
                text = logs[0].read_text(errors="replace")
                for tier in ("gpu", "host"):
                    row[f"{tier}_monitor_requests"] = text.count(
                        f"[downgrade][monitor] [{tier.upper()}:0] memory pressure:"
                    )
                if not case["proactive"] and (
                    row["gpu_monitor_requests"] or row["host_monitor_requests"]
                ):
                    raise ValueError(
                        "Proactive monitor request with monitor_period=0ms"
                    )
                ref = args.references / f"q{q:02}"
                candidate = collect.answer(worker, "sirius", q, 1)
                row["answer_sha256"] = sha(candidate)
                row["answer"] = validation.validate_answer(
                    module,
                    ref / "result.txt",
                    candidate,
                    q,
                    ref / "expanded-ties.txt" if q in (3, 18) else None,
                )
                if not row["answer"]["correct"]:
                    raise ValueError("Independent CPU answer mismatch")
                row["status"] = "success"
            except (Exception, KeyboardInterrupt) as error:
                row["error"] = str(error) or "Interrupted"
                row["traceback"] = traceback.format_exc()
            if record is None:
                saved_record = (
                    case_output
                    / f"worker{q:03}"
                    / "runs/sf10000/cold"
                    / f"q{q:02}"
                    / "worker-record.json"
                )
                if saved_record.exists():
                    record = json.loads(saved_record.read_text())
            if row["status"] != "success" and record and record.get("pid"):
                started = int(datetime.fromisoformat(record["started_utc"]).timestamp())
                try:
                    kernel = subprocess.run(
                        [
                            "sudo",
                            "-n",
                            "journalctl",
                            "-k",
                            "--since",
                            f"@{started}",
                            "--no-pager",
                            "-o",
                            "short-iso",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    (case_output / f"q{q:02}-kernel.log").write_text(
                        kernel.stdout + kernel.stderr
                    )
                    row["kernel_journal_exit_code"] = kernel.returncode
                    row["linux_oom_kill"] = bool(
                        kernel.returncode == 0
                        and f"Killed process {record['pid']} " in kernel.stdout
                    )
                except (OSError, subprocess.TimeoutExpired) as error:
                    row["kernel_diagnostic_error"] = str(error)
            row["worker_record"] = record
            row["query_oom"] = bool(
                after_all_q9
                and row["status"] != "success"
                and record
                and record.get("source_config_sha256") == config_hash
                and query_oom_evidence(record)
            )
            if scratch:
                row["scratch_cleanup"] = clear_scratch(scratch)
            row["reported_runtime_s"] = (
                "OOM"
                if row["query_oom"]
                else (
                    f">{query_timeout_s}"
                    if query_timed_out(row)
                    else (
                        f"{row['runtime_s']:.6f}"
                        if row["status"] == "success"
                        else None
                    )
                )
            )
            rows[case["name"]].append(row)
            save(case_output / f"q{q:02}-result.json", row)
            publish()
            print(
                json.dumps(
                    dict(
                        case=case["name"],
                        query=q,
                        status=row["status"],
                        runtime_s=row["runtime_s"],
                        error=row["error"],
                    )
                ),
                flush=True,
            )
            if row["status"] != "success" and not continuation:
                if tolerate_timeouts:
                    if query_timed_out(row) or row["query_oom"]:
                        continue
                    raise ValueError(f"Q{q} non-timeout failure: {row['error']}")
                return False
        return all(row["status"] == "success" for row in rows[case["name"]])

    publish()
    complete = False
    try:
        complete = run_matrix(
            planned, execute, publish, continue_after_failure=tolerate_timeouts
        )
        after, after_manifest, _ = guide.inventory(client, args.input)
        if after != objects or after_manifest != manifest_bytes:
            raise ValueError("Dataset changed during the ablation")
        if any(sha(Path(p)) != value for p, value in fixed.items()):
            raise ValueError("Config, engine binary or harness changed")
        if any(sha(Path(p)) != value for p, value in reference_hashes.items()):
            raise ValueError("Independent CPU references changed")
        save(
            output / "postflight.json",
            dict(dataset_unchanged=True, engine_and_baseline_unchanged=True),
        )
    except (Exception, KeyboardInterrupt) as error:
        complete = False
        campaign_errors.append(str(error) or "Interrupted")
        for name, state in states.items():
            if state == "running":
                states[name] = "failed"
        save(
            output / "campaign-error.json",
            dict(error=str(error), traceback=traceback.format_exc()),
        )
    finally:
        for name, state in states.items():
            if state == "not_started":
                states[name] = "skipped_after_failure"
        publish()
        save(
            output / "finished.json",
            dict(
                complete=complete, finished_utc=datetime.now(timezone.utc).isoformat()
            ),
        )
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
