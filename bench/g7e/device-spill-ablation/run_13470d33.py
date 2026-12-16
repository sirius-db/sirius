# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Two cold SF10k passes per case on 13470d33 with the 26b5caba timing harness."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import run as ab

STUDY = ab.HERE / "results/20261216-main13470d33"
META = json.loads((STUDY / "provenance.json").read_text())
PIN = META["run"]["source_commit"]
TIMEOUT = 1800
RETRY = "96-off-off"
# Preserve the execution order of the separate sweeps, excluding the old 0.85 run.
CASES = (
    "32-off-off",
    "64-off-off",
    "32-on-off",
    "64-on-off",
    "32-on-on",
    "64-on-on",
    RETRY,
    "96-on-off",
    "96-on-on",
)
STEPS = [(i, q) for i in (1, 2) for q in ab.QUERIES]
MONITOR = re.compile(
    r"\[downgrade\]\[monitor\].*(?:memory pressure: requesting downgrade|request done:)"
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def config(case):
    return STUDY / "configs" / f"{case}.yaml"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def extract_harness(target):
    """Read only the pinned timing module and its three local dependencies."""
    target.mkdir()
    for name, expected in META["harness_sha256"].items():
        revision = META["harness_commit"] + ":test/tpch_performance/" + name
        path = target / name
        path.write_bytes(
            subprocess.check_output(["git", "-C", str(ab.HERE), "show", revision])
        )
        check(ab.sha(path) == expected, f"Harness mismatch: {name}")


def reference_hashes(root, sql_hash):
    hashes = {}
    for q in ab.QUERIES:
        folder = root / f"q{q:02}"
        proof = json.loads((folder / "provenance.json").read_text())
        check(
            proof["independent_cpu"]
            and proof["matching_sql_sha256"] == sql_hash
            and proof["sha256"] == ab.sha(folder / "result.txt"),
            f"Invalid CPU reference for Q{q}",
        )
        names = ["provenance.json", "result.txt"]
        if q in (3, 18):
            names.append("expanded-ties.txt")
        for name in names:
            hashes[f"q{q:02}/{name}"] = ab.sha(folder / name)
    return hashes


def generate_references(args, runner, collect, harness, sql_hash):
    """Use standalone DuckDB and the guide's expanded Q3/Q18 boundary queries."""
    refs = args.references.resolve()
    refs.mkdir(parents=True, exist_ok=False)
    for q in ab.QUERIES:
        folder = refs / f"q{q:02}"
        folder.mkdir()
        worker = folder / "cpu"
        with (folder / "cpu.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(ab.GUIDE / "worker.py"),
                    "--engine-root",
                    str(runner.ENGINE),
                    "--harness-dir",
                    str(harness),
                    "--output",
                    str(worker),
                    "--input",
                    args.input,
                    "--sf",
                    "10000",
                    "--kind",
                    "reference",
                    "--queries",
                    str(q),
                    "--iterations",
                    "1",
                    "--cpu-temp",
                    str(args.generate_references.resolve()),
                ],
                env=runner.worker_environment(10000, "reference"),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        answer = folder / "result.txt"
        shutil.copyfile(collect.answer(worker, "duckdb", q), answer)
        if q in (3, 18):
            shutil.copyfile(
                worker / f"q{q}-expanded-ties.txt", folder / "expanded-ties.txt"
            )
        ab.save(
            folder / "provenance.json",
            dict(
                independent_cpu=True,
                sha256=ab.sha(answer),
                matching_sql_sha256=sql_hash,
                input=args.input,
            ),
        )


def report_row(case, iteration, values):
    """Sum only validated times. A timeout bounds a suite only with full coverage."""
    budget, proactive, compression = case.split("-")
    valid = [Decimal(x) for x in values if x and x[0].isdigit()]
    total = sum(valid, Decimal(0))
    timeouts = values.count(">1800")
    issues = [
        f"Q{i} " + ("timeout" if x == ">1800" else "OOM")
        for i, x in enumerate(values, 1)
        if x in ("OOM", ">1800")
    ]
    status = ", ".join(issues) or ("Complete" if len(valid) == 22 else "Skipped")
    full = ""
    if len(valid) + timeouts == 22:
        full = (">" if timeouts else "") + f"{total + TIMEOUT * timeouts:.6f}"
    return [
        "96 GB preset (0.95)" if budget == "96" else budget + " GiB",
        proactive.upper(),
        compression.upper(),
        "OFF",
        str(iteration),
        status,
        str(len(valid)),
        f"{total:.6f}" if valid else "",
        full,
        *values,
    ]


def write_report(output, results, resumed):
    with (output / "ablation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "GPU budget",
                "Proactive",
                "Compression",
                "External cache",
                "Pass",
                "Status",
                "Validated",
                "Validated sum (s)",
                "Q1-Q22 sum or bound (s)",
                *[f"Q{q}" for q in ab.QUERIES],
            ]
        )
        for case in sorted(results):
            for i in (1, 2):
                values = [results[case].get(f"{i}/{q}", "Skipped") for q in ab.QUERIES]
                row = report_row(case, i, values)
                if resumed and case == RETRY and i == 1:
                    row[5] += " (resumed)"
                writer.writerow(row)


def resume(previous, identity):
    finished = json.loads((previous / "finished.json").read_text())
    check(
        finished["verified"]
        and finished["results_sha256"] == ab.sha(previous / "results.json"),
        "Previous results are incomplete or changed",
    )
    check(
        json.loads((previous / "identity.json").read_text()) == identity,
        "Retry requires the same instance, build, settings, references and data",
    )
    results = json.loads((previous / "results.json").read_text())
    prior = results[RETRY]
    check(
        set(prior) == {f"1/{q}" for q in range(1, 10)} and prior["1/9"] == "OOM",
        "Expected terminal Q9 OOM in pass 1 of the 96 GB both-off case",
    )
    for q in range(1, 9):
        check(Decimal(prior[f"1/{q}"]) > 0, "Missing validated Q1-Q8 prefix")
    del prior["1/9"]
    return results


def measure(runner, collect, validation, module, refs, harness, case, q, cfg):
    record = runner.run_worker(
        10000,
        "cold",
        [q],
        cfg,
        output_root=runner.ROOT / f"worker{q:03}",
        harness_dir=harness,
    )
    worker = Path(record["directory"])
    events = collect.events(worker)
    check(
        record.get("query_timeout_s") == TIMEOUT and record["kernel_tls"]["correct"],
        f"Missing timed query or kTLS proof in {worker}",
    )
    check(
        record["source_config_sha256"] == META["settings_sha256"][cfg.name],
        "Unexpected worker YAML",
    )
    check(
        [
            e["enable_external_file_cache"]
            for e in events
            if e["event"] == "duckdb_cache_policy"
        ]
        == [False]
        and not any(e.get("phase") == "warmup" for e in events),
        "Cache or warmup policy changed",
    )
    check(
        [e["harness_sha256"] for e in events if e["event"] == "worker_start"]
        == [META["harness_sha256"]["performance_test.py"]],
        "Timing harness changed",
    )
    if case.endswith("-off-off"):
        for log in worker.glob("benchmark/*/log_dir/*.log"):
            with log.open(errors="replace") as stream:
                check(
                    not any(MONITOR.search(line) for line in stream),
                    "Unexpected proactive spill",
                )
    runtime = collect.timings(worker).get((q, 1))
    if record["exit_code"] or record["timed_out"]:
        if ab.query_timed_out(
            dict(status="failed", runtime_s=runtime, worker_record=record)
        ):
            return ">1800"
        if runtime is None and ab.query_oom_evidence(record, worker):
            return "OOM"
        raise RuntimeError(f"Unexpected worker failure in {worker}")
    check(
        runtime is not None
        and 0 < runtime <= TIMEOUT
        and collect.verify_config(worker, cfg)
        and collect.gpu_evidence(worker, q, 1, events)["correct"],
        f"Invalid GPU result in {worker}",
    )
    ref = refs / f"q{q:02}"
    proof = validation.validate_answer(
        module,
        ref / "result.txt",
        collect.answer(worker, "sirius", q),
        q,
        ref / "expanded-ties.txt" if q in (3, 18) else None,
    )
    ab.save(worker / "answer-check.json", proof)
    check(proof["correct"], f"CPU reference mismatch in {worker}")
    return f"{runtime:.6f}"


def run_case(values, steps, execute):
    for i, q in steps:
        result = execute(i, q)
        values[f"{i}/{q}"] = result
        if result == "OOM":
            break


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument(
        "--generate-references",
        type=Path,
        metavar="NVME_TEMP",
        help="Build a new CPU reference directory first, using this local scratch path",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retry-q9-from", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.retry_q9_from and args.generate_references:
        parser.error("Reuse the initial CPU references for a Q9 retry")
    cases = (RETRY,) if args.retry_q9_from else CASES
    steps = STEPS[8:] if args.retry_q9_from else STEPS
    session = STUDY / "session.sql"
    settings = {p.name: ab.sha(p) for p in [session, *map(config, CASES)]}
    check(settings == META["settings_sha256"], "Study YAML or SQL changed")
    plan = dict(
        source_commit=PIN,
        harness_commit=META["harness_commit"],
        cases=cases,
        configs={c: str(config(c)) for c in cases},
        steps_per_case=steps,
        query_timeout_s=TIMEOUT,
        stop_case_on_terminal_oom=True,
        session_sql=session.read_text(),
        retry_from=str(args.retry_q9_from) if args.retry_q9_from else None,
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    import boto3
    import duckdb
    import yaml

    guide, runner, collect, validation, identify, verify_s3, tls = ab.dependencies()
    engine = args.source_dir.resolve()
    output = args.output.resolve()
    check(
        git(engine, "rev-parse", "HEAD") == PIN
        and not git(engine, "status", "--porcelain"),
        "Use a clean built engine at " + PIN,
    )
    duck = git(engine / "duckdb", "rev-parse", "HEAD")
    check(
        duck == META["run"]["duckdb_source_commit"]
        and duck.startswith(duckdb.__git_revision__),
        "DuckDB Python client must match the pinned submodule",
    )
    ec2 = identify()
    check(
        ec2["instanceType"] == "g7e.8xlarge" and ec2["region"] == "eu-west-2",
        "Run on a London g7e.8xlarge",
    )
    tls()
    dataset = verify_s3(args.input, ec2["region"])
    client = boto3.client("s3", region_name=ec2["region"])
    objects, manifest, data = guide.inventory(client, args.input)
    check(data["scale_factor"] == 10000, "Expected SF10000")
    sql_hash = ab.sha(engine / "test/performance/queries.py")
    check(sql_hash == META["harness_sha256"]["queries.py"], "TPC-H SQL changed")
    binaries = [
        engine / "build/release/install/lib64/libsirius.so.0.0.0",
        engine / "sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension",
    ]
    output.mkdir(parents=True, exist_ok=False)
    harness = output / "harness"
    extract_harness(harness)
    runner.ENGINE, runner.REGION, runner.INPUT = engine, ec2["region"], args.input
    if args.generate_references:
        generate_references(args, runner, collect, harness, sql_hash)
    refs = reference_hashes(args.references, sql_hash)
    sys.path.insert(0, str(harness))
    import performance_test as module

    ab.save(output / "plan.json", plan)
    ab.save(output / "inventory.json", objects)
    (output / "manifest.json").write_bytes(manifest)
    identity = dict(
        instance=ec2["instanceId"],
        dataset=dataset,
        input=args.input,
        source_commit=PIN,
        settings=settings,
        reference_hashes=refs,
        harness=META["harness_commit"],
        binaries={p.name: ab.sha(p) for p in binaries},
        inventory=ab.sha(output / "inventory.json"),
        manifest=ab.sha(output / "manifest.json"),
    )
    ab.save(output / "identity.json", identity)
    results = resume(args.retry_q9_from, identity) if args.retry_q9_from else {}
    runner.ITERATIONS, runner.QUERY_TIMEOUT_S, runner.WORKER = (
        1,
        TIMEOUT,
        ab.HERE / "worker.py",
    )
    for case in cases:
        check(
            runner.storage_for(config(case))["disk_spill_enabled"],
            "Missing local spill",
        )
    disk = yaml.safe_load(config(cases[0]).read_text())["sirius"]["memory"]["disk"]
    scratch = ab.claim_scratch(Path(disk["downgrade_root_dirs"]), output)
    for case in cases:
        cfg = config(case)
        values = results.setdefault(case, {})
        runner.ROOT = output / case
        runner.ROOT.mkdir()
        (runner.ROOT / "session.sql").write_text(plan["session_sql"])
        with (runner.ROOT / "smoke.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(ab.HERE / "smoke_13470d33.py"),
                    str(harness),
                    args.input,
                    str(cfg),
                    str(runner.ROOT / "smoke"),
                ],
                env=runner.worker_environment(10000, "cold", cfg),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

        def execute(i, q):
            runner.ROOT = output / case / f"iteration{i}"
            runner.ROOT.mkdir(parents=True, exist_ok=True)
            (runner.ROOT / "session.sql").write_text(plan["session_sql"])
            check(ab.sha(cfg) == settings[cfg.name], "Study config changed")
            result = measure(
                runner,
                collect,
                validation,
                module,
                args.references,
                harness,
                case,
                q,
                cfg,
            )
            ab.clear_scratch(scratch)
            print(case, i, q, result, flush=True)
            return result

        run_case(values, steps, execute)
        ab.save(output / "results.json", results)
        write_report(output, results, bool(args.retry_q9_from))
    after, after_manifest, _ = guide.inventory(client, args.input)
    check(objects == after and manifest == after_manifest, "S3 data changed")
    check(
        identity["binaries"] == {p.name: ab.sha(p) for p in binaries}
        and refs == reference_hashes(args.references, sql_hash),
        "Build or references changed",
    )
    ab.clear_scratch(scratch)
    (scratch[0] / ".ablation-owner").unlink()
    ab.save(
        output / "finished.json",
        dict(
            verified=True, cases=cases, results_sha256=ab.sha(output / "results.json")
        ),
    )


if __name__ == "__main__":
    main()
