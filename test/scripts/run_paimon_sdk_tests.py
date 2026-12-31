#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Run the SDK-on Catch2 groups and require discovery and execution evidence."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

CORPUS = Path(__file__).resolve().parents[1] / "cpp/integration/data/paimon_conformance"
sys.path.insert(0, str(CORPUS))
from catch_reports import read_discovery, verify_execution  # noqa: E402
from run_e2e import (
    CASES,
    HISTORY_CASES,
    SHARED_NATIVE_MODULES,
    digest,
    unique_object,
)  # noqa: E402


PLAN_CASES = {
    "Paimon bounds supplied schema before parsing even without a snapshot",
    "Paimon budget coordinator parks and resumes pressured scans",
    "Paimon distinguishes statement floors regardless of the last registered scan",
    "Paimon credits only unused pool allowance to the host balance",
    "Paimon protects unreturned scan pools during layout construction",
    "Paimon layout construction and execution floors fit in either binding order",
    "Paimon validates corrupt file metadata before zero-row declines",
    "Paimon checks empty bindings and rejects unsupported inputs before admission",
    "Paimon protects progress and shares spare capacity across two scans",
    "Paimon retires the filesystem before modules on every planning exit",
    "Paimon plans bound and historical append snapshots without authorizing direct reads",
    "Paimon preserves an empty binding and never replaces an expired snapshot",
    "Paimon rejects incompatible bindings and field maps before reading data",
    "Paimon plans Java uncompressed Avro manifests and enforces the block limit",
    "Paimon enforces cumulative manifest limits before decoding admitted bytes",
    "Paimon retains the reservation through the last consumer and releases on stop",
    "Paimon preserves corrupt input failures through later refusals and reopens",
}

DESCRIPTOR_CASES = {
    "Paimon keeps both explicit and predicate-derived partition pruning",
    "Two simultaneous Paimon plans settle separate slots of one budget",
    "Paimon validates every decimal pruning literal before SDK conversion",
    "Paimon authorizes only snapshot-bound and historical append snapshots",
    "Paimon RAW keeps the grant and checks all writer fields for narrow projections",
    "Paimon SDK predicate pushdown validates filters and binds per-file descriptors",
    "Paimon charges retained file predicates to disjoint statement pool grants",
    "Paimon charges live file mappings once across two scans",
    "Paimon keeps inline file predicates without borrowing deletion vector capacity",
    "Paimon discards over-budget file predicates atomically and checks cancellation",
    "Paimon reads fragmented deletion frames and rejects incomplete input",
    "Paimon validates positions even when the entire file is visible",
    "Paimon declines lookup merge before requesting a reader schema",
}

# Require critical cases per translation unit. Execute all peers with the same tag.
COMPONENT_CASES = {
    "append": {
        "paimon_append": {
            "Paimon filters physical INT64 decimals and retains residual NULL rows",
            "Paimon predicates only trust current INT64 statistics with type order",
            "Paimon trace appends only to regular files",
            "Paimon scheduled RAW exposes exact reader rows once after decode",
            "Paimon budgets only translatable reader predicates before building device literals",
            "Paimon only reports capacity for valid pre-execution grants",
            "Paimon projected chunks stay between the leading magic and the serialized footer",
            "Paimon append prunes Parquet row groups and applies reader pushdown filters safely",
            "Paimon mapped append decodes writer names and synthesizes only explicit constants",
            "Adaptive Paimon claims respect skew, envelope, grant pressure and observed work",
            "Paimon contention rechecks a smaller prefix then atomically tries the minimum",
            "Paimon retries only typed open exhaustion and cuts only at an accepted prefix",
            "Paimon adaptive source retries a smaller group before the minimum or waiting",
            "Paimon append retires a stopped job and late device failure before reopening",
        },
        "paimon_mor": {
            "Paimon MERGE reads metadata and payload before resolving versions"
        },
        "paimon_admission_failure": {
            "Paimon admission contains LIMIT and join failures and serves the next waiter"
        },
        "paimon_limit_fanout": {
            "Paimon parked scan retires only when every wired consumer is done"
        },
    },
    "dv": {
        "paimon_dv": {
            "Paimon charges only selected deletion bytes across disjoint batches",
            "Paimon deletion vectors use file positions across skipped groups and mixed files",
            "Paimon deletion vectors hide the old file across reinsertion and reread",
        },
    },
    "mor": {
        "paimon_merge_group": {
            "Only valid Paimon groups can decline for capacity",
            "Paimon charges both runs even when very few keys overlap",
            "Paimon budgets reinsert runs and compacted output separately",
        },
        "paimon_deduplicate": {
            "Paimon packs fragmented date runs and checks every section boundary",
            "Paimon suppresses an older insert across a selection boundary",
            "Paimon applies a stale-value filter after version resolution",
            "Paimon validates decoded runs before concatenating physical sections",
        },
    },
}

NATIVE_CASES = {
    "paimon_mor": {
        "Paimon MERGE never schedules a prefix or borrows the delivery grant"
    },
    "paimon_append": {
        "Native Append delivers the bound SDK snapshot after cancellation",
        "Paimon admission follows producer wiring to a join source",
        "Paimon retries only before the scheduled append take",
        "Paimon retries only before taking the scheduled MOR input",
        "Paimon retries only before taking the scheduled DV input",
        "Paimon DV distinguishes the minimum grant from compaction headroom",
        "Paimon DV compaction accounts for temporary storage within retired decode space",
        "Paimon DV pruning fits both mask allocations before scheduled decode",
        "Paimon binds DV scratch per original file before registration",
    },
    "paimon_merge_group": {
        "Paimon bounds retained layout storage before descriptor conversion"
    },
    "paimon_deduplicate": {"Paimon independent merge grants retire out of order"},
}

DV_SDK_CASES = {
    "dv3073sdk_host": {
        "Paimon DV distinguishes the planning pool limit from allocator failure",
        "Paimon DV reservation bounds actual peak and returns partial allocations on refusal",
        "Paimon descriptor retains original bitmap coordinates across nonadjacent groups",
        "Paimon shared DV reads overlap allocation and release without mixing file positions",
        "Paimon packed DV checks all descriptors before reading and restarts file positions",
        "Paimon descriptor distinguishes missing decisions from a file with no deletions",
        "Paimon descriptor rejects a missing referenced index without exposing its path",
    },
    "dv3073sdk_device": {
        "Paimon descriptor filters decoded Paimon files at snapshots four six and four"
    },
}

CAPABILITY_CASES = {
    "Paimon native SQL requires the selected keyed reader before admission",
    "Paimon statement floor decline preserves the bound join in every registration order",
    "Paimon MOR value pushdown preserves snapshot visibility",
}

MOR_POLICY_CASES = {
    "Paimon MERGE admits whole splits by file demand and validates their runs",
    "Paimon MERGE handle shares cover running and retiring groups",
}

READ_PLAN_CASES = {
    "Exported schema owns temporary column metadata",
    "One snapshot maps two writer schemas before visibility and residual projection",
    "Admitted RAW layouts preserve partition values, grants and cancellation",
    "A zero-column physical projection preserves the verified row domain",
    "Missing writer fields and malformed decoded arrays cannot become NULL",
    "Mapped MERGE retains sequence, kind and key before reduction",
    "Physical plan checks independence and every file before dispatch",
    "Physical plan advertises only whole-row system-sequence Deduplicate",
    "Physical MERGE retains section and nonmonotone file ordinals",
    "RAW visibility uses original 64-bit positions and clears tail bits",
    "MERGE checks decoded order across batches, files and sections",
}

POLICY_CASES = {
    "A failed physical inventory cannot erase a bound Paimon veto",
    "The replan veto only matches explicit Paimon table functions",
    "A Paimon name can only veto acceleration and cannot override sibling policies",
}

SESSION_CASE = "Paimon GPU planning is a session request"
SESSION_REQUIRED = {
    SESSION_CASE,
    "Paimon conservative predicate translator extracts safe pushdown trees",
    "Paimon partition equality uses the optimized scan binding and keeps the residual",
    "Paimon copy diagnostics retain input refusals without guessing split eligibility",
    "Paimon shares effective space limits once and keeps physical group capacity",
    "Paimon dynamic HOST share credits existing spill headroom before dividing queries",
    "Paimon dynamic HOST admission leaves space for concurrent consumers",
    "Paimon dynamic admission rechecks overlapping plans and protects DISK writers",
    "Paimon dynamic FD shares retain spare opens beside DV indexes and merge groups",
    "Paimon dynamic SDK shares protect input progress across preparation windows",
    "Paimon dynamic planning slot follows the last HOST reservation owner",
    "Paimon dynamic Q10 rounds once and rejects a one-byte short grant",
    "A Paimon planning decline returns the snapshot bound before publication",
    "Paimon authentication reports an unavailable or untrusted provider",
    "Opaque Paimon fallback respects CTE definition order",
    "Only safe opaque Paimon predicates can use the original CPU plan",
}
SIGNED_SQL = "[paimon_signed_sql]"
SIGNED_CASES = {
    "A signed provider loaded before Sirius retains its binding",
    "Bound Paimon joins keep their original rows or fail before execution",
    "Paimon wide scans preserve safe bound fallback",
}
NATIVE_SIGNED_CASES = SIGNED_CASES | {
    "Paimon signed scans distinguish schema publication from snapshot expiry",
    "Paimon signed admission cancels and resumes behind occupied SQL slots",
    "Paimon planning and device waits honor query deadlines",
    "Paimon HOST admission waits outside the execution slot",
}

ORACLE_CASES = {
    "Paimon SDK distinguishes a table without snapshots from an unknown snapshot",
    "Paimon SDK exposes deletion masks at snapshot four",
    "Paimon SDK exposes complete merge runs at snapshot three",
    "Paimon SDK copies append rows at the bound snapshot before closing the reader",
    "Paimon SDK optimized PK planning omits a live row at the same snapshot",
}


ARROW_STOP_CASES = {
    "Qualified Arrow preserves independent cancellation before and during next",
    "Arrow in-flight reads preserve coordinator stop intent",
}

# Extra tests with these tags must also execute. The common Arrow suite is
# independent of the optional SDK and guards its effect on the linked binary.
GROUPS = {
    "plan": ("[paimon_append_plan]", len(PLAN_CASES), PLAN_CASES),
    "oracle": ("[paimon_sdk_oracle]", len(ORACLE_CASES), ORACLE_CASES),
    "arrow": ("[arrow_driver]", 44, ARROW_STOP_CASES),
}


def canonical_directory(raw, variable):
    path = Path(raw)
    if not path.is_absolute():
        raise ValueError(f"Expected an absolute directory path in {variable}")
    return path.resolve(strict=True)


def canonical_parent(raw, variable):
    path = Path(raw)
    if not path.is_absolute() or not path.name:
        raise ValueError(f"Expected an absolute file path in {variable}")
    return path.parent.resolve(strict=True) / path.name


def descriptor_receipt(binary, config, revisions, env, provider_sha):
    lib = canonical_directory(
        env["SIRIUS_TEST_PAIMON_SDK_LIB_DIR"], "SIRIUS_TEST_PAIMON_SDK_LIB_DIR"
    )
    provider = canonical_parent(
        env["SIRIUS_PAIMON_TEST_EXTENSION"], "SIRIUS_PAIMON_TEST_EXTENSION"
    )
    corpus = CORPUS.resolve(strict=True)
    paths = {
        "duckdb_host": binary,
        "sirius": binary,
        "paimon_provider": provider,
        "paimon_sdk": lib / "libpaimon.so",
        "config": config,
        "fixture_manifest": corpus / "manifest.json",
        **{role: lib / name for role, name in SHARED_NATIVE_MODULES.items()},
    }
    receipt = {
        "revisions": revisions,
        "runtime_images": {
            "host": "duckdb_host",
            "backend": "duckdb_host",
            "provider": "paimon_provider",
            "sdk": "paimon_sdk",
            **{role: role for role in SHARED_NATIVE_MODULES},
        },
        "artifacts": {
            role: {"path": str(path), "sha256": digest(path)}
            for role, path in paths.items()
        },
    }
    if receipt["artifacts"]["paimon_provider"]["sha256"] != provider_sha:
        raise ValueError("Provider SHA256 changed before descriptor execution")
    path = config.with_name("descriptor-inputs.json")
    path.write_text(json.dumps(receipt, indent=2))
    return path


def run_direct(binary, reports, revisions, provider_sha, ci_revisions=None):
    """Use the same installed binary and provider as the signed SQL controls."""
    with binary.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    corpus = CORPUS.resolve(strict=True)
    provider = canonical_parent(
        os.environ["SIRIUS_PAIMON_TEST_EXTENSION"], "SIRIUS_PAIMON_TEST_EXTENSION"
    )
    sdk_lib = None
    if revisions is not None or os.environ.get("SIRIUS_TEST_PAIMON_SDK_LIB_DIR"):
        sdk_lib = canonical_directory(
            os.environ["SIRIUS_TEST_PAIMON_SDK_LIB_DIR"],
            "SIRIUS_TEST_PAIMON_SDK_LIB_DIR",
        )
    for group in ("pair", "history"):
        root = reports.resolve() / group
        telemetry = root / "telemetry"
        telemetry.mkdir(parents=True)
        config = root / "integration.yaml"
        config.write_text(
            (corpus.parents[1] / "integration.yaml").read_text()
            + "\n  telemetry:\n    enable_quent: true\n    enable_nvtx: false\n"
            + f"    output_directory: {json.dumps(str(telemetry))}\n"
        )
        env = dict(
            os.environ,
            SIRIUS_PAIMON_E2E_ARTIFACTS=str(root),
            SIRIUS_METADATA_TEST_WAREHOUSE=str(corpus / "warehouse"),
            SIRIUS_PAIMON_TEST_EXTENSION=str(provider),
            SIRIUS_TEST_INTEGRATION_CONFIG=str(config),
            SIRIUS_TEST_LOG_DIR=str(root),
            SIRIUS_TEST_SINGLE_GPU="1",
        )
        if sdk_lib is not None:
            env["SIRIUS_TEST_PAIMON_SDK_LIB_DIR"] = str(sdk_lib)
        flags = []
        if revisions is not None:
            receipt = descriptor_receipt(binary, config, revisions, env, provider_sha)
            flags = ["--descriptor-sdk", "--input-receipt", str(receipt)]
            if ci_revisions is not None:
                flags.extend(["--ci-build-revisions", str(ci_revisions)])
        subprocess.run(
            [
                sys.executable,
                str(CORPUS / "run_e2e.py"),
                *flags,
                "--group",
                group,
                "--binary",
                str(binary),
                "--sha256",
                sha,
                "--output",
                str(root),
            ],
            env=env,
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("reports", type=Path)
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument(
        "--stock-controls",
        action="store_true",
        help="Test only the stock SDK and shared Arrow when native planning is absent",
    )
    profile.add_argument(
        "--planner-read-plan",
        action="store_true",
        help="Require physical planning without the native scan, DV and MOR groups",
    )
    profile.add_argument(
        "--read-plan",
        "--descriptor",
        action="store_true",
        help="Require the physical read plan, native scan, DV and MOR build",
    )
    parser.add_argument(
        "--provider-sha256", help="Expected Community extension digest for signed SQL"
    )
    parser.add_argument("--sql-policy", choices=("bound", "session"))
    parser.add_argument(
        "--descriptor-revisions",
        type=Path,
        help="Shared SDK source revisions for both native SQL groups",
    )
    parser.add_argument(
        "--ci-build-revisions",
        type=Path,
        help="Optional CI build-revisions.txt record for checkout verification",
    )
    parser.add_argument(
        "--component",
        choices=COMPONENT_CASES,
        action="append",
        default=[],
        help="Require a standalone component (repeatable, all implied by --read-plan)",
    )
    args = parser.parse_args()
    revisions = None
    ci_revisions = None
    if args.ci_build_revisions and not args.descriptor_revisions:
        parser.error("--ci-build-revisions requires --descriptor-revisions")
    if args.descriptor_revisions:
        if not args.read_plan or args.sql_policy != "session":
            parser.error(
                "--descriptor-revisions requires --read-plan --sql-policy session"
            )
        revisions = json.loads(
            args.descriptor_revisions.read_bytes(), object_pairs_hook=unique_object
        )
        if not isinstance(revisions, dict):
            parser.error("Expected a revision object")
        if args.ci_build_revisions:
            raw_ci = args.ci_build_revisions
            if not raw_ci.is_absolute():
                raw_ci = Path.cwd() / raw_ci
            ci_revisions = canonical_parent(str(raw_ci), "--ci-build-revisions")
    if args.sql_policy:
        if not args.provider_sha256:
            parser.error("--sql-policy requires --provider-sha256")
        provider = canonical_parent(
            os.environ["SIRIUS_PAIMON_TEST_EXTENSION"], "SIRIUS_PAIMON_TEST_EXTENSION"
        )

        # The policy cases LOAD paimon from the pinned Linux host's default
        # extension directory. Never hash a separate user-supplied copy.
        installed = (
            canonical_directory(os.environ["HOME"], "HOME")
            / ".duckdb/extensions/v2.0.1/linux_amd64/paimon.duckdb_extension"
        )
        if provider != installed:
            parser.error(f"Expected signed provider under HOME at {installed}")

        def check_provider():
            actual = digest(provider)
            if actual != args.provider_sha256:
                raise ValueError(
                    f"Provider SHA256 mismatch: expected {args.provider_sha256}, got {actual}"
                )

        check_provider()
    elif args.provider_sha256:
        parser.error("--provider-sha256 requires --sql-policy")
    binary = args.binary.resolve(strict=True)
    groups = GROUPS.copy()
    if args.read_plan or args.planner_read_plan:
        plan = PLAN_CASES - {
            "Paimon plans bound and historical append snapshots without authorizing direct reads"
        }
        plan.update(DESCRIPTOR_CASES)
        groups["plan"] = ("[paimon_append_plan]", len(plan), plan)
    if args.read_plan:
        groups["read-plan"] = (
            "[paimon_read_plan]",
            len(READ_PLAN_CASES),
            READ_PLAN_CASES,
        )
        groups["merge"] = (
            "[paimon_sdk_merge]",
            1,
            {
                "Paimon MERGE binds the physical plan to the scheduled files and partition"
            },
        )
    else:
        print("Native read plan and merge: NOT RUN", flush=True)
    components = COMPONENT_CASES if args.read_plan else args.component
    for component in components:
        for tag, cases in COMPONENT_CASES[component].items():
            required = cases | NATIVE_CASES.get(tag, set()) if args.read_plan else cases
            groups[tag] = (f"[{tag}]", len(required), required)
    if args.sql_policy:
        policy = POLICY_CASES.copy()
        if args.sql_policy == "session":
            policy.update(SESSION_REQUIRED)
            if args.read_plan:
                policy.update(MOR_POLICY_CASES)
        if args.read_plan:
            policy.add(
                "Paimon trace requires a regular file without following symlinks"
            )
        groups["policy"] = ("[paimon_sql_policy]", len(policy), policy)
        signed = NATIVE_SIGNED_CASES if args.read_plan else SIGNED_CASES
        groups["signed-sql"] = (SIGNED_SQL, len(signed), signed)
    keyed_env = {}
    if args.read_plan:
        # Require the two disjoint hidden groups exactly once. The signed SQL
        # database override must not redirect the committed DV fixtures.
        default_keyed = CORPUS.resolve(strict=True).parent / "paimon_keyed/tpch.db"
        keyed_env["SIRIUS_TEST_DV_ROOT"] = str(default_keyed.resolve(strict=True))
        for tag, required in DV_SDK_CASES.items():
            groups[tag] = (f"[{tag}]", len(required), required)
    if args.read_plan and args.sql_policy == "session":
        keyed_db = os.environ.get("SIRIUS_PAIMON_KEYED_DB")
        if keyed_db is None:
            keyed_db = str(default_keyed)
        if keyed_db:
            keyed_path = canonical_directory(keyed_db, "SIRIUS_PAIMON_KEYED_DB")
            keyed_env["SIRIUS_PAIMON_KEYED_DB"] = str(keyed_path)
            groups["capabilities"] = (
                "[paimon_signed_capabilities]",
                len(CAPABILITY_CASES),
                CAPABILITY_CASES,
            )
        else:
            print(
                "Signed keyed capabilities NOT RUN (no SIRIUS_PAIMON_KEYED_DB)",
                flush=True,
            )
    for group, (selector, minimum, required) in groups.items():
        if group == "plan" and args.stock_controls:
            print("plan: NOT RUN (stock controls only)", flush=True)
            continue
        output = args.reports.resolve() / group
        output.mkdir(parents=True)
        env = {**os.environ, **keyed_env, "SIRIUS_TEST_LOG_DIR": str(output)}
        command = [
            str(binary),
            selector,
            "--reporter",
            "xml",
            "--rng-seed",
            "3621848082",
        ]
        discovery = output / "discover.xml"
        execution = output / "run.xml"
        subprocess.run(
            [*command, "--list-tests", "--out", str(discovery)], env=env, check=True
        )
        locations = read_discovery(discovery, selector, minimum, required)
        subprocess.run(
            [*command, "--success", "--out", str(execution)], env=env, check=True
        )
        count = verify_execution(execution, selector, locations)
        print(f"{group}: {count} cases passed", flush=True)
    if args.read_plan and args.sql_policy == "session":
        run_direct(binary, args.reports, revisions, args.provider_sha256, ci_revisions)
        direct = "Direct pair and history passed"
    else:
        for key, selector, required in (
            ("pair", "[paimon_e2e]", CASES),
            ("history", "[paimon_e2e_history]", HISTORY_CASES),
        ):
            output = args.reports.resolve() / key
            output.mkdir()
            listing = output / "discover.xml"
            subprocess.run(
                [
                    str(binary),
                    selector,
                    "--list-tests",
                    "--reporter",
                    "xml",
                    "--out",
                    str(listing),
                ],
                env={**os.environ, "SIRIUS_TEST_LOG_DIR": str(output)},
                check=True,
            )
            if (
                read_discovery(listing, selector, len(required), required).keys()
                != required
            ):
                raise ValueError(f"Unexpected hidden cases for {selector}")
        direct = "Direct pair and history NOT RUN (requires a physical read plan and SQL routing)"
    if args.sql_policy:
        check_provider()
    print(direct, flush=True)
    message = (
        "Stock SDK and Arrow passed. Native planning NOT RUN."
        if args.stock_controls
        else "Selected SDK groups passed"
    )
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write(f"- {message}\n- {direct}\n")


if __name__ == "__main__":
    main()
