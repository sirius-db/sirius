#!/usr/bin/env python3
"""TPC-H on Distributed Sirius on one node, through its gateway: one Slurm job per session, or
local sessions inside a Slurm job that holds the node (--launcher local).

One run folder (--out) holds everything: plan.json, the resolved Sirius config, the generated
scripts and SQL, the client output and the reports. Steps, in order:

  plan ...              record and check the inputs
  preflight --out DIR   check the tools, the node, the dataset and the build
  full      --out DIR   the 22 queries (or a selection), --runs times each
  report    --out DIR   print the results again; also works while a run is in progress

run_tpch.sh calls these steps. Standard library only: the head node has no duckdb module.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import expected_answers  # noqa: E402
import queries  # noqa: E402

TPCH_TABLES = "customer lineitem nation orders part partsupp region supplier".split()
PIXI_PATH = 'export PATH="${PIXI_HOME:-$HOME/.pixi}/bin:$PATH"'
# Seconds without a heartbeat from session.sh after which its Slurm job cancels itself.
HEARTBEAT_STALE = 600
# Seconds between two heartbeats, and between two checks that the runner still runs.
HEARTBEAT_EVERY = 30
# A session stops itself when this process is gone: the runner that started `full`.
RUNNER_ENV = "SIRIUS_BENCH_RUNNER"
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
ENGINE = "d-sirius"
q = shlex.quote


def say(*parts):
    print("[bench]", *parts, flush=True)


def die(message, code=1):
    print(f"[bench] ERROR: {message}", file=sys.stderr, flush=True)
    sys.exit(code)


def load(out):
    path = Path(out) / "plan.json"
    if not path.is_file():
        die(f"no plan in {out}: run `plan` first")
    return json.loads(path.read_text())


def save(plan):
    (Path(plan["out"]) / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")


# ---------------------------------------------------------------------------- inputs


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value}: give 1 or more")
    return value


def tpch_ids(text):
    """'1-22' or '1,6,12' -> ['Q1', 'Q6', 'Q12']."""
    numbers = []
    for part in str(text).split(","):
        lo, _, hi = part.strip().partition("-")
        lo, hi = int(lo), int(hi or lo)
        if not 1 <= lo <= hi <= 22:
            raise ValueError(
                "TPC-H queries are numbers from 1 to 22, and a range goes up, "
                "such as 1-22 or 1,6,12"
            )
        numbers += range(lo, hi + 1)
    return [f"Q{n}" for n in numbers]


def cmd_plan(args):
    for name in ("checkout", "data", "expected", "out"):
        if not getattr(args, name).startswith("/"):
            die(f"--{name.replace('_', '-')}: give an absolute path")
    config = Path(args.config)
    if not config.is_file():
        die(f"--config {args.config} is not a readable file here")
    text = config.read_text()
    if "@SPILL@" in text:
        if not args.spill_dir:
            die("this config has @SPILL@: give --spill-dir", 2)
        text = text.replace("@SPILL@", args.spill_dir)
    env = {}
    for item in args.env or []:
        key, sep, value = item.partition("=")
        if not sep:
            die(f"--env {item}: expected KEY=VALUE")
        env[key] = value
    if args.setup_sql and not Path(args.setup_sql).is_file():
        die(f"--setup-sql: {args.setup_sql} is not a readable file here")
    try:
        sessions = [tpch_ids(group) for group in args.sessions.split(";")]
    except ValueError as error:
        die(str(error))

    out_dir = Path(args.out)
    if (out_dir / "plan.json").exists():
        die(f"{args.out} already holds a plan: pick a new run folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(text)
    plan = {
        "branch": args.branch,
        "commit": args.commit,
        "checkout": args.checkout.rstrip("/"),
        "data": args.data.rstrip("/"),
        "expected": args.expected.rstrip("/"),
        "sf": str(args.sf),
        "node": args.node,
        "launcher": args.launcher,
        "partition": args.partition,
        "time_limit": args.time_limit,
        "config_label": str(config),
        "config_file": str(out_dir / "config.yaml"),
        "env": env,
        "statement_timeout": args.statement_timeout,
        "setup_sql": args.setup_sql,
        "pre_sql": args.pre_sql,
        "queries": [qid for group in sessions for qid in group],
        "sessions": sessions,
        "runs": args.runs,
        "answers_dir": args.answers_dir,
        "keep_answers": args.keep_answers,
        "spill_dir": args.spill_dir,
        "out": str(out_dir),
    }
    save(plan)
    say(
        f"plan saved in {out_dir}/plan.json: SF{plan['sf']}, {len(plan['queries'])} queries "
        f"in {len(sessions)} session(s), {plan['runs']} run(s) each, node {plan['node']}"
    )


# ---------------------------------------------------------------------------- node


def node_sh(plan, script, minutes=5):
    """Runs a shell snippet on the node, where /scratch is visible."""
    if plan.get("launcher") == "local":
        return subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            timeout=60 * minutes,
        )
    cmd = ["srun", "-N1", "-n1", f"--time={minutes}", "-w", plan["node"]]
    cmd += ["-p", plan["partition"]] if plan["partition"] else []
    return subprocess.run(cmd + ["bash", "-c", script], capture_output=True, text=True)


def node_facts(plan):
    c, d, o = q(plan["checkout"]), q(plan["data"]), q(plan["out"])
    script = "\n".join(
        [
            "echo HOST=$(hostname)",
            *[
                f"echo TABLE_{t}=$(ls {d}/{q(t)}/*.parquet 2> /dev/null | wc -l)"
                for t in TPCH_TABLES
            ],
            f"[ -e {c}/build/release/libsirius.so ] && [ -x {c}/gateway/build/release/duckdb ] && echo BUILD=yes || echo BUILD=no",
            f"[ -e {c}/.git ] && echo \"COMMIT=$(git -C {c} log -1 --format='%h %s')\" && "
            f"echo BRANCH=$(git -C {c} rev-parse --abbrev-ref HEAD) && "
            f"echo DIRTY=$(git -C {c} status --porcelain --untracked-files=no | wc -l) && "
            f"echo HEAD=$(git -C {c} rev-parse HEAD)",
            f"[ -d {o} ] && echo OUT=yes || echo OUT=no",
            f"[ -f {q(plan['expected'])}/manifest.json ] && "
            f"echo \"REF_MANIFEST=$(tr -d '\\n' < {q(plan['expected'])}/manifest.json)\"",
            *[
                f"[ -f {q(plan['expected'])}/q{n:02d}.parquet ] || echo NO_EXPECTED=q{n:02d}.parquet"
                for n in sorted({int(qid[1:]) for qid in plan["queries"]})
            ],
        ]
    )
    result = node_sh(plan, script)
    facts = dict(
        line.split("=", 1) for line in result.stdout.splitlines() if "=" in line
    )
    facts["NO_EXPECTED"] = [
        line.split("=", 1)[1]
        for line in result.stdout.splitlines()
        if line.startswith("NO_EXPECTED=")
    ]
    if result.returncode != 0 or "HOST" not in facts:
        die(f"could not run a check on {plan['node']}: {result.stderr.strip()[-400:]}")
    return facts


# Run on the node with the checkout's Python: the head node has no duckdb module.
COUNT_SUPPLIERS = """
import sys
import duckdb
data = sys.argv[1].replace("'", "''")
print("SUPPLIERS=%d" % duckdb.sql(f"SELECT count(*) FROM read_parquet('{data}/supplier/*.parquet')").fetchall()[0][0])
"""


def write_queries(folder):
    """Writes the 22 TPC-H query texts of ../queries.py, DuckDB's tpch_queries() (the
    validation parameters, Q11 for SF1), to folder as q1.sql to q22.sql."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    for n in range(1, 23):
        (folder / f"q{n}.sql").write_text(queries.QUERIES[f"q{n}"] + ";\n")


def count_suppliers(plan):
    """The row count of the dataset's supplier table (10,000 per unit of scale factor)."""
    env = [
        f"export {key}={q(value)}"
        for key, value in sorted(plan["env"].items())
        if key.startswith(("PIXI_", "RATTLER_"))
    ]
    script = "\n".join(
        [
            *env,
            PIXI_PATH,
            f"cd {q(plan['checkout'])} && pixi run python -I - {q(plan['data'])} << 'PY'",
            COUNT_SUPPLIERS.strip(),
            "PY",
        ]
    )
    result = node_sh(plan, script)
    if result.returncode != 0:
        die(
            f"could not count the suppliers of {plan['data']} on {plan['node']}: "
            f"{result.stderr.strip()[-400:]}"
        )
    found = re.search(r"^SUPPLIERS=(\d+)$", result.stdout, re.M)
    return int(found.group(1)) if found else None


def queries_sha256(folder):
    """The identity of the 22 query texts in folder (q1.sql to q22.sql), for REF's manifest."""
    texts = [[n, (Path(folder) / f"q{n}.sql").read_text()] for n in range(1, 23)]
    return hashlib.sha256(json.dumps(texts).encode()).hexdigest()


def reference_fingerprint(sf, folder):
    return {
        "format": 1,
        "benchmark": "tpch",
        "sf": int(sf),
        "queries_sha256": queries_sha256(folder),
    }


def reference_problems(plan, manifest_text):
    """Why REF cannot check this run: its manifest names another scale factor or other query
    texts, or it has none. The run's texts are in <out>/queries by now."""
    fix = f"bench.py reference --expected {plan['expected']} --sf {plan['sf']}"
    if not manifest_text:
        return [f"{plan['expected']} has no manifest.json: write it once with `{fix}`"]
    try:
        stored = json.loads(manifest_text)["fingerprint"]
    except (ValueError, KeyError, TypeError) as e:
        return [f"{plan['expected']}/manifest.json is unreadable: {e}"]
    current = reference_fingerprint(plan["sf"], Path(plan["out"]) / "queries")
    differ = expected_answers.mismatch(stored, current)
    if differ:
        return [
            f"{plan['expected']} was made for another run: {', '.join(differ)} differ "
            f"(it says SF {stored.get('sf')}, this run is SF {plan['sf']})"
        ]
    return []


def cmd_reference(args):
    """Writes REF's manifest.json: its scale factor and the query texts of ../queries.py."""
    import tempfile

    missing = [
        n
        for n in range(1, 23)
        if not (Path(args.expected) / f"q{n:02d}.parquet").is_file()
    ]
    if missing:
        die(f"{args.expected} lacks the expected answers of queries {missing}")
    with tempfile.TemporaryDirectory() as folder:
        write_queries(folder)
        fingerprint = reference_fingerprint(args.sf, folder)
    expected_answers.write_manifest(
        args.expected, fingerprint, [f"q{n:02d}" for n in range(1, 23)]
    )
    say(f"wrote {args.expected}/manifest.json: SF {args.sf}")


def slurm_gpus(node):
    """GPUs of the node from Slurm's own records: a step without a GPU may not see any."""
    text = subprocess.run(
        ["scontrol", "show", "node", node], capture_output=True, text=True
    ).stdout
    found = re.search(r"gpu(?::[^:,()\s]+)?:(\d+)", text)
    return int(found.group(1)) if found else None


def local_gpus():
    """GPUs this machine's processes see: those of the Slurm allocation inside a job."""
    result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    return sum(line.startswith("GPU ") for line in result.stdout.splitlines()) or None


def cmd_preflight(args):
    plan = load(args.out)
    local = plan.get("launcher") == "local"
    tools = ("nvidia-smi",) if local else ("sbatch", "srun", "squeue", "scancel")
    missing = [t for t in tools if not shutil.which(t)]
    if missing:
        die("not on PATH here: " + ", ".join(missing))
    facts = node_facts(plan)
    host, problems = facts["HOST"], []
    empty = [t for t in TPCH_TABLES if facts.get(f"TABLE_{t}", "0") == "0"]
    if empty:
        problems.append(
            f"{host}: no Parquet files in {plan['data']}/<table>/ for {', '.join(empty)}"
        )
    if facts["NO_EXPECTED"]:
        problems.append(
            f"{host}: no expected answer in {plan['expected']} for "
            + ", ".join(facts["NO_EXPECTED"])
        )
    if facts.get("OUT") != "yes":
        problems.append(f"{host}: the run folder {plan['out']} is not visible there")
    if facts.get("BUILD") != "yes":
        problems.append(
            f"{host}: no build in {plan['checkout']}: build it on the node with "
            "`pixi run build-distributed` (README.md)"
        )
    want, have = plan.get("commit"), facts.get("HEAD")
    if want and not (have and have.startswith(want)):
        problems.append(
            f"{host}: the checkout is at {(have or '?')[:9]}, the plan says {want[:9]}"
        )
    gpus = local_gpus() if local else slurm_gpus(plan["node"])
    if not gpus:
        problems.append(
            f"{host}: nvidia-smi lists no GPU"
            if local
            else f"{host}: Slurm does not list its GPU count"
        )
    say(
        f"{host}: dataset {'incomplete' if empty else 'ok'}, {gpus or '?'} GPU(s), "
        f"build {facts.get('COMMIT', 'absent')}"
    )
    write_queries(Path(plan["out"]) / "queries")
    suppliers = count_suppliers(plan)
    if suppliers != 10000 * int(plan["sf"]):
        problems.append(
            f"{plan['data']}: supplier has {suppliers} rows, SF {plan['sf']} has "
            f"{10000 * int(plan['sf'])}: DATA is not the dataset of this scale"
        )
    problems += reference_problems(plan, facts.get("REF_MANIFEST"))
    if problems:
        plan["preflight"] = "failed"
        save(plan)
        die("preflight failed:\n  " + "\n  ".join(problems))
    plan.update(
        preflight="ok",
        ranks=gpus,
        build={
            "commit": facts.get("COMMIT", "?"),
            "head": have,
            # A detached checkout answers HEAD: the plan's label names it then.
            "branch": (
                facts.get("BRANCH")
                if facts.get("BRANCH") not in (None, "HEAD")
                else plan["branch"]
            ),
            "dirty_files": facts.get("DIRTY", "?"),
        },
    )
    save(plan)
    say(f"preflight ok: {gpus} ranks. Next: full --out {plan['out']}")


# ---------------------------------------------------------------------------- SQL


def query_text(plan, qid):
    path = Path(plan["out"]) / "queries" / f"q{int(qid[1:])}.sql"
    if not path.is_file():
        die(f"no {path}: run `preflight` first")
    text = path.read_text().strip().rstrip(";").strip()
    if qid == "Q11":
        literals = set(re.findall(r"\*\s*(0\.0+[1-9]\d*)\b", text))
        if len(literals) != 1:
            die("Q11: the fraction is not in the query text once")
        text = text.replace(literals.pop(), queries.q11_fraction(plan["sf"]))
    if "$q$" in text:
        die(f"{qid}: a query cannot contain $q$")
    return text


def client2(plan, run_dir, answers):
    """The second client: it runs the queries and writes each answer as a Parquet file."""
    lines = [
        "#!/usr/bin/env bash",
        "# Generated by bench.py. This client attaches the gateway but does not CONNECT: its",
        "# statements run here and reach the gateway through quack_query_by_name, so COPY writes",
        "# the Parquet files on this side. The init file holds the token: owner only.",
        "set -euo pipefail",
        "state=$HOME/.sirius/gateways/$SIRIUS_CLUSTER",
        "gateway='' gateway_token='' gateway_fingerprint=''",
        "# shellcheck disable=SC1091",
        'source "$state/gateway.conf"',
        "(",
        "  umask 077",
        "  {",
        '    echo "SET GLOBAL http_timeout = 86400;"',
        "    echo \"ATTACH 'quack:$gateway' AS sirius (TOKEN '$gateway_token'"
        "${gateway_fingerprint:+, SSL_FINGERPRINT '$gateway_fingerprint'});\"",
        '  } > "$state/client2.init.sql"',
        ")",
        f"mkdir -p {q(str(answers))}",
        f"cd {q(plan['checkout'])}",
        "exec pixi run gateway/build/release/duckdb -unsigned -no-agent -bail "
        f'-init "$state/client2.init.sql" < {q(str(run_dir))}/run2.sql',
    ]
    return "\n".join(lines) + "\n"


def write_sql(plan, run_dir, ids, answers):
    """The connected client makes the views; the second client runs the queries."""
    lines = [".mode csv", ".timer on"]
    if plan["setup_sql"]:
        lines.append(Path(plan["setup_sql"]).read_text().strip())
    # The gateway runs a SET on every worker; one it refuses fails the run (the client bails).
    lines += [
        f"{s.strip()};" for s in (plan.get("pre_sql") or "").split(";") if s.strip()
    ]
    data = plan["data"].replace("'", "''")
    lines += [
        f"CREATE OR REPLACE VIEW \"{t}\" AS FROM read_parquet('{data}/{t}/*.parquet');"
        for t in TPCH_TABLES
    ]
    folder = str(answers).replace("'", "''")
    body = [".mode csv", ".timer on"]
    for qid in ids:
        text = query_text(plan, qid)
        for run in range(1, plan["runs"] + 1):
            # The statement's time is the query, the fetch and the write of the file.
            body += [
                f"SELECT '{qid} run {run}' AS marker;",
                f"COPY (FROM quack_query_by_name('sirius', $q${text}$q$)) "
                f"TO '{folder}/{qid}-run{run}.parquet';",
            ]
    (run_dir / "run.sql").write_text("\n".join(lines) + "\n")
    (run_dir / "run2.sql").write_text("\n".join(body) + "\n")
    (run_dir / "status.sql").write_text(".mode csv\nFROM sirius_gateway_status();\n")
    (run_dir / "client2.sh").write_text(client2(plan, run_dir, answers))


# ---------------------------------------------------------------------------- launch


def session_env(plan, run_dir):
    env = dict(
        plan["env"],
        SIRIUS_WORKER_LOG_ROOT=str(run_dir / "worker-logs"),
        SIRIUS_CONFIG_FILE=plan["config_file"],
    )
    if plan["statement_timeout"]:
        env["SIRIUS_GATEWAY_STATEMENT_TIMEOUT"] = str(plan["statement_timeout"])
    return env


def client_steps(plan, run_dir):
    c, r = q(plan["checkout"]), q(str(run_dir))
    client = "pixi run sirius-client"
    return (
        f"{PIXI_PATH}; cd {c} && git log -1 --oneline > {r}/env.txt; "
        f"{client} -bail < {r}/run.sql > {r}/client.txt 2>&1"
        f" && bash {r}/client2.sh > {r}/client2.txt 2>&1; rc=$?; "
        f"{client} < {r}/status.sql >> {r}/client.txt 2>&1; (exit $rc)"
    )


def session_script(plan, run_dir):
    if plan.get("launcher") == "local":
        return local_session_script(plan, run_dir)
    return slurm_session_script(plan, run_dir)


def local_session_script(plan, run_dir):
    """One session on this machine, for a run inside a Slurm job that already holds the
    node: the gateway and one rank per GPU (scripts/sirius_node.sh), then the two clients,
    then the gateway and the ranks are stopped."""
    c, r = q(plan["checkout"]), q(str(run_dir))
    env = dict(
        session_env(plan, run_dir),
        SIRIUS_GATEWAY_MIN_WORKERS=str(plan["ranks"]),
        SIRIUS_GATEWAY_JOIN_WAIT="300",
    )
    spill = [f"mkdir -p {q(plan['spill_dir'])}"] if plan.get("spill_dir") else []
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            "# Generated by bench.py: one session, the gateway and fresh ranks on this machine.",
            "set -uo pipefail",
            PIXI_PATH,
            *[f"export {key}={q(value)}" for key, value in sorted(env.items())],
            'export SIRIUS_CLUSTER="dsirius-$$"    # the client finds the gateway by this name',
            'state="$HOME/.sirius/gateways/$SIRIUS_CLUSTER"',
            "gateway_pid= node_pid= step= watch=",
            "cleanup()",
            "{",
            "  local pids",
            "  kill $watch 2> /dev/null",
            '  pids="$step $node_pid $gateway_pid"',
            "  kill $pids 2> /dev/null",
            "  for _ in $(seq 30); do kill -0 $pids 2> /dev/null || break; sleep 2; done",
            "  kill -9 $pids 2> /dev/null",
            '  rm -rf "$state"',
            "}",
            "trap cleanup EXIT",
            "trap 'exit 143' TERM INT HUP",
            f'runner="${{{RUNNER_ENV}:-$PPID}}"',
            "# A runner that is gone stops the session.",
            f'while kill -0 $$ && kill -0 "$runner"; do sleep {HEARTBEAT_EVERY}; done 2> /dev/null &&',
            "  kill -0 $$ 2> /dev/null && echo 'the runner is gone: stopping' && kill -TERM $$ &",
            "watch=$!",
            "if ss -ltn | grep -E ':(9494|950[0-9]|2700[0-9]) '; then",
            "  echo 'ports in use: an old gateway or rank still runs'; exit 1",
            "fi",
            *spill,
            "set +u    # the activation scripts read unset variables",
            f"cd {c} && eval \"$(pixi shell-hook)\" || {{ echo 'no pixi environment'; exit 1; }}",
            "set -u",
            f"scripts/sirius_gateway.sh --serve > {r}/gateway.out 2>&1 &",
            "gateway_pid=$!",
            'until (. "$state/gateway.conf" && exec 3<> "/dev/tcp/${gateway%:*}/${gateway##*:}") 2> /dev/null; do',
            f'  kill -0 "$gateway_pid" 2> /dev/null || {{ echo "no gateway: see {r}/gateway.out"; exit 1; }}',
            "  sleep 1    # the file is there before the port listens",
            "done",
            f"scripts/sirius_node.sh > {r}/node.out 2>&1 &    # one rank per GPU",
            "node_pid=$!",
            f'echo "gateway up; sending {r}/run.sql"',
            "# In the background: a signal ends `wait` at once, not after the last query.",
            f"bash -c {q(client_steps(plan, run_dir))} &",
            "step=$!",
            'wait "$step"',
            "rc=$? step=",
            "sleep 5    # the workers flush their logs every 3 s",
            "exit $rc",
            "",
        ]
    )


def slurm_session_script(plan, run_dir):
    """One session is one Slurm job with fresh ranks: the gateway and one rank per GPU
    (scripts/sirius_slurm.sbatch), then the two clients, then the job is cancelled."""
    c, r = q(plan["checkout"]), q(str(run_dir))
    env = session_env(plan, run_dir)
    sbatch = [
        "sbatch",
        "--parsable",
        "-N1",
        f"--ntasks-per-node={plan['ranks']}",
        "-w",
        q(plan["node"]),
        "--exclusive",
        "-o",
        f"{r}/job.out",
        "--job-name=sirius",
        "--gpus-per-task=1",
    ]
    sbatch += ["-p", q(plan["partition"])] if plan["partition"] else []
    sbatch += [f"--time={plan['time_limit']}"] if plan["time_limit"] else []
    # Wrapped, so that it works when the checkout and the spill folder are visible on the node
    # only. The engine does not create its spill folder.
    spill = f"mkdir -p {q(plan['spill_dir'])} && " if plan.get("spill_dir") else ""
    # SIGKILL leaves session.sh no time to cancel the job. The job cancels itself once the
    # session stops touching its heartbeat file.
    watchdog = (
        f"{{ while sleep 60; do [ $(( $(date +%s) - $(stat -c %Y {r}/heartbeat 2> /dev/null || echo 0) )) "
        f"-lt {HEARTBEAT_STALE} ] || {{ echo 'the session that started this job is gone: "
        'cancelling it\'; scancel "$SLURM_JOB_ID"; }; done; } & '
    )
    # Only the watchdog goes to the background: `a && b && { ...; } &` would background the
    # whole list, cd included.
    inner = (
        f"{spill}cd {c} || exit 1; {watchdog}"
        f"SLURM_SUBMIT_DIR={c} exec bash scripts/sirius_slurm.sbatch"
    )
    steps = client_steps(plan, run_dir)
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            "# Generated by bench.py: one session, one Slurm job with fresh ranks.",
            "set -uo pipefail",
            PIXI_PATH,
            *[f"export {key}={q(value)}" for key, value in sorted(env.items())],
            "job= step= beat=",
            "cleanup()",
            "{",
            "  kill $beat $step 2> /dev/null",
            '  [ -n "$job" ] || return 0',
            '  scancel "$job" 2> /dev/null',
            "  # The job's own exit removes its gateway folder, but can leave it behind half-removed.",
            '  for _ in $(seq 30); do squeue -j "$job" -h -o %T 2> /dev/null | grep -q . || break; sleep 2; done',
            '  rm -rf "$HOME/.sirius/gateways/$job"',
            "}",
            "trap cleanup EXIT",
            "trap 'exit 143' TERM INT HUP",
            f"touch {r}/heartbeat",
            f'runner="${{{RUNNER_ENV}:-$PPID}}"',
            "# The beat stops with the session; a runner that is gone stops the session.",
            f'while kill -0 $$ && kill -0 "$runner"; do touch {r}/heartbeat; sleep {HEARTBEAT_EVERY}; done 2> /dev/null &&',
            "  kill -0 $$ 2> /dev/null && echo 'the runner is gone: stopping' && kill -TERM $$ &",
            "beat=$!",
            f"job=$({' '.join(sbatch)} --wrap {q(inner)}) || {{ echo 'sbatch failed'; exit 1; }}",
            "job=${job%%;*}",
            f'echo "$job" > {r}/job.id',
            'echo "job $job submitted; waiting for the gateway"',
            'until [ -s "$HOME/.sirius/gateways/$job/gateway.conf" ]; do',
            f'  squeue -j "$job" -h -o %T | grep -q . || {{ echo "job $job ended before the gateway was up: see {r}/job.out"; exit 1; }}',
            "  sleep 5",
            "done",
            f'echo "gateway up; sending {r}/run.sql"',
            'export SIRIUS_CLUSTER="$job"    # the client finds the gateway by this name',
            "# In the background: a signal ends `wait` at once, not after the last query.",
            f'srun --jobid="$job" --overlap -N1 -n1 --gpus=0 bash -c {q(steps)} &',
            "step=$!",
            'wait "$step"',
            "rc=$? step=",
            "sleep 5    # the workers flush their logs every 3 s",
            "exit $rc",
            "",
        ]
    )


def cmd_full(args):
    plan = load(args.out)
    if plan.get("preflight") != "ok":
        die("run `preflight` first")
    out = Path(plan["out"])
    run_dir = out / "full"
    if run_dir.exists() and any(run_dir.iterdir()):
        die(f"{run_dir} is not empty: pick a new run folder")
    run_dir.mkdir(exist_ok=True)
    # The answers can go to a folder that only the node can write: the node creates it.
    answers = Path(plan["answers_dir"]) if plan["answers_dir"] else run_dir
    # A session is one job with new ranks. Each gets a subfolder: s1, s2, ...
    parts = [(f"s{k}", group) for k, group in enumerate(plan["sessions"], 1)]
    for name, group in parts:
        (run_dir / name).mkdir()
        write_sql(plan, run_dir / name, group, answers / name / "answers")
        (run_dir / name / "session.sh").write_text(session_script(plan, run_dir / name))
    (run_dir / "meta.json").write_text(
        json.dumps(
            {
                "answers": str(answers),
                "parts": [name for name, _ in parts],
                "started": now(),
            }
        )
    )
    say(
        f"{len(plan['queries'])} queries x {plan['runs']} run(s) on {plan['ranks']} ranks, "
        f"node {plan['node']}, in {len(parts)} session(s)"
    )
    if args.dry_run:
        say(f"dry run: scripts and SQL written under {run_dir}, nothing started")
        return
    rc, stopped = 0, []
    # run_tpch.sh, or whoever started `full`: SIGKILL there leaves this process running.
    env = dict(os.environ, **{RUNNER_ENV: str(os.getppid())})

    def stop(signum, _frame):
        # session.sh cancels its Slurm job on SIGTERM; SIGKILL would leave the job running.
        stopped.append(signum)
        session.send_signal(signal.SIGTERM)

    for name, group in parts:
        say(f"session {name}: {', '.join(group)}")
        session = subprocess.Popen(
            ["bash", str(run_dir / name / "session.sh")], env=env
        )
        handlers = {s: signal.signal(s, stop) for s in STOP_SIGNALS}
        try:
            rc = session.wait()
        finally:
            for s, handler in handlers.items():
                signal.signal(s, handler)
        if stopped:
            (run_dir / "rc").write_text(f"{rc}\n")
            say(
                f"stopped by signal {stopped[0]} in session {name}; its job is cancelled"
            )
            sys.exit(128 + stopped[0])
        if rc:  # do not start the next session on a node where this one failed
            break
    fetch_answer_checks(plan, run_dir, answers, [name for name, _ in parts])
    (run_dir / "rc").write_text(f"{rc}\n")
    sys.exit(0 if report(plan) else 1)


# ---------------------------------------------------------------------------- results


def now():
    return datetime.now().isoformat(timespec="seconds")


def parse_client(path, ids):
    """The second 'Run Time' after a marker is the query's; the first is the marker's own."""
    times, errors, status_rows = {}, [], 0
    current, seen = None, 0
    with open(path, encoding="utf-8", errors="replace") as file:
        for raw in file:
            line = raw.rstrip("\r\n")
            marker = re.fullmatch(r'"?(.+?) run (\d+)"?', line.strip())
            if marker and marker.group(1) in ids:
                current, seen = (marker.group(1), int(marker.group(2))), 0
                continue
            timed = re.match(r"Run Time \(s\): real ([0-9.]+)", line)
            if timed and current:
                seen += 1
                if seen == 2:
                    times[current] = float(timed.group(1))
                    current = None
                continue
            if re.search(r"\bError\b", line):
                where = (
                    f"{current[0]} run {current[1]}" if current else "outside a query"
                )
                errors.append((where, line.strip()[:300]))
            if ",up,ready," in line:
                status_rows += 1
    return times, errors, status_rows


def scan_rank_logs(run_dir, parts):
    paths, limit = Counter(), 500 * 1024 * 1024
    logs = [
        p
        for name in parts
        for p in (run_dir / name / "worker-logs").rglob("*")
        if p.is_file()
    ]
    if not logs or sum(p.stat().st_size for p in logs) > limit:
        return None
    for log in logs:
        with open(log, encoding="utf-8", errors="replace") as file:
            for line in file:
                path = re.search(
                    r"exchange: worker \d+ .*-> worker \d+ .*: (.+)$", line.rstrip()
                )
                if path:
                    paths[path.group(1)] += 1
    return paths


def write_runtimes(plan, out, times):
    """metadata.json and csv/runtimes.csv in the layout of ../performance_test.py, so that one
    reader takes both. Iterations count from 0 there; a query without a time gets nan.
    """
    (out / "csv").mkdir(exist_ok=True)
    with open(out / "csv" / "runtimes.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["engine", "query", "iteration", "runtime_s"])
        for run in range(1, plan["runs"] + 1):
            total, count = 0.0, 0
            for qid in plan["queries"]:
                seconds = times.get((qid, run))
                writer.writerow(
                    [
                        ENGINE,
                        qid.lower(),
                        run - 1,
                        "nan" if seconds is None else f"{seconds:.6f}",
                    ]
                )
                if seconds is not None:
                    total, count = total + seconds, count + 1
            if count:
                writer.writerow([ENGINE, "TOTAL", run - 1, f"{total:.6f}"])
    build = plan["build"]
    metadata = {
        "benchmark": "tpch",
        "commit": build["head"],
        "branch_name": build["branch"],
        "date": json.loads((out / "full" / "meta.json").read_text())["started"],
        "iterations": plan["runs"],
        "engine": ENGINE,
        "scale_factor": int(plan["sf"]),
        "data_source": plan["data"],
        "queries": [qid.lower() for qid in plan["queries"]],
        "runtime_file": "csv/runtimes.csv",
        "nodes": 1,
        "ranks": plan["ranks"],
        "config": plan["config_label"],
        "pre_sql": plan.get("pre_sql"),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def report(plan):
    out = Path(plan["out"])
    run_dir = out / "full"
    meta = json.loads((run_dir / "meta.json").read_text())
    parts = meta["parts"]
    done = (run_dir / "rc").is_file()
    times, errors, ups = {}, [], {}
    for name in parts:
        for file in ("client.txt", "client2.txt"):
            path = run_dir / name / file
            if path.is_file():
                found = parse_client(path, set(plan["queries"]))
                times.update(found[0])
                errors += found[1]
                ups[name] = ups.get(name, 0) + found[2]
    # A finished run with no client output (a job that ended before its gateway was up) still
    # gets a FAIL summary and the result files, so that a caller finds them.
    if not ups and not done:
        say(f"no client output yet under {run_dir}")
        return False
    ready = min(ups.get(name, 0) for name in parts)
    short = [name for name in parts if ups.get(name, 0) != plan["ranks"]]
    runs = range(1, plan["runs"] + 1)
    expected = [(n, r) for n in plan["queries"] for r in runs]
    problems = []
    if done and (run_dir / "rc").read_text().strip() != "0":
        problems.append(
            f"the client or the launcher exited with {(run_dir / 'rc').read_text().strip()}"
        )
    problems += [f"{where}: {text}" for where, text in errors[:10]]
    lost = [f"{n} run {r}" for n, r in expected if (n, r) not in times]
    if done and lost:
        problems.append("no time for " + ", ".join(lost))
    if done and short:
        problems.append(
            f"{ready} of {plan['ranks']} ranks were up and ready in the final status "
            f"of session {', '.join(short)}"
        )
    answer_line, answer_problems, answer_status = check_answers(plan, run_dir, parts)
    if done:
        problems += answer_problems
        # The form of performance_test.py's validation.csv, so one reader takes both.
        with open(out / "validation.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["query", "status"])
            writer.writerows([qid, answer_status[qid]] for qid in plan["queries"])
    write_runtimes(plan, out, times)

    state = "in progress" if not done else ("FAIL" if problems else "PASS")
    lines = [
        f"# TPC-H full: {state}",
        "",
        f"- Branch `{plan['build']['branch']}`, build `{plan['build']['commit']}`",
        f"- {plan['ranks']} ranks on node {plan['node']}",
        f"- Dataset `{plan['data']}`, scale factor {plan['sf']}",
        f"- Sirius config: {plan['config_label']} (`{plan['config_file']}`)",
        f"- Q11 fraction {queries.q11_fraction(plan['sf'])} (0.0001 / SF)",
        "",
        "| Query | " + " | ".join(f"run {r} (s)" for r in runs) + " | best (s) |",
        "|---|" + "---|" * (plan["runs"] + 1),
    ]
    totals = [0.0] * (plan["runs"] + 1)
    complete = [True] * (plan["runs"] + 1)
    for n in plan["queries"]:
        row = [times.get((n, r)) for r in runs]
        row.append(min((t for t in row if t is not None), default=None))
        for i, value in enumerate(row):
            totals[i] += value or 0
            complete[i] &= value is not None
        lines.append(
            f"| {n} | "
            + " | ".join("" if v is None else f"{v:.2f}" for v in row)
            + " |"
        )
    lines.append(
        "| **Total** | "
        + " | ".join(
            f"**{t:.1f}**" if c else "incomplete" for t, c in zip(totals, complete)
        )
        + " |"
    )
    paths = scan_rank_logs(run_dir, parts)
    lines += [
        "",
        "## Checks",
        f"- Ranks up and ready in the final status: {ready} of {plan['ranks']}",
        f"- Lines with an error in the client output: {len(errors)}",
    ]
    if paths is not None:
        lines.append(
            "- Exchange paths in the worker logs: "
            + ("; ".join(f"{k} ({v})" for k, v in paths.items()) or "none logged")
        )
    kept = (
        "the answers" if plan.get("keep_answers") else "the answers that do not match"
    )
    lines.append(f"- {answer_line}; {kept} are under `{meta['answers']}/s*/answers`")
    if problems:
        lines += ["", "## Problems", *[f"- {p}" for p in problems]]
    text = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(text)
    print(text)
    say(f"written: {run_dir}/summary.md, {out}/csv/runtimes.csv, {out}/metadata.json")
    return done and not problems


def cmd_report(args):
    plan = load(args.out)
    if not (Path(plan["out"]) / "full" / "meta.json").is_file():
        die("nothing has run yet in this folder")
    report(plan)


# ---------------------------------------------------------------------------- answers

# The ORDER BY of the queries whose correct answers can hold different rows among those tied with
# the last row at the LIMIT: those rows are compared on these sort keys only.
LIMIT_TIES = {
    "Q3": [("revenue", "DESC"), ("o_orderdate", "ASC")],
    "Q18": [("o_totalprice", "DESC"), ("o_orderdate", "ASC")],
}
ANSWER_FILE = re.compile(r"Q(\d+)-run(\d+)\.parquet")
NO_EXPECTED_ANSWER = "no expected answer"
# The statuses of validation.csv, from best to worst; a query takes its worst run's.
STATUS_RANK = ("success", "error", "validation")


def compare_answers(answers, expected):
    """{"Q1-run1": None or what differs} for a run's answers against <expected>/qNN.parquet. It
    needs duckdb, so it runs on the node with the checkout's Python."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")  # the output is the JSON on stdout
    found = {}
    for path in sorted(Path(answers).glob("*.parquet")):
        match = ANSWER_FILE.fullmatch(path.name)
        if not match:
            continue
        qid = f"Q{int(match.group(1))}"
        want = Path(expected) / f"q{int(match.group(1)):02d}.parquet"
        found[f"{qid}-run{int(match.group(2))}"] = (
            expected_answers.compare_parquet(con, path, want, LIMIT_TIES.get(qid))
            if want.is_file()
            else f"{NO_EXPECTED_ANSWER} {want.name}"
        )
    return found


def check_answers(plan, run_dir, parts):
    """(summary line, problems, status of each query) from the compare results that the node
    wrote for each session. A query's status is that of performance_test.py's validation.csv:
    success, validation (a run's answer differs) or error (a run's answer was not compared).
    """
    got, problems = {}, []
    for name in parts:
        path = run_dir / name / "answer-check.json"
        if not path.is_file():
            continue
        # The shell's redirect creates the file before the compare runs on the node, so a compare
        # that died leaves it empty or cut short.
        try:
            results = json.loads(path.read_text())
        except ValueError:
            results = None
        if isinstance(results, dict):
            got.update(results)
        else:
            problems.append(
                f"{name}: the answer check did not finish ({path.name} holds no result)"
            )
    wanted = [(qid, r) for qid in plan["queries"] for r in range(1, plan["runs"] + 1)]
    matched, status = 0, {}
    for qid, run in wanted:
        key = f"{qid}-run{run}"
        if key not in got or (got[key] or "").startswith(NO_EXPECTED_ANSWER):
            problems.append(
                f"{qid} run {run}: answer not checked{': ' + got[key] if got.get(key) else ''}"
            )
            found = "error"
        elif got[key]:
            problems.append(f"{qid} run {run}: wrong answer: {got[key]}")
            found = "validation"
        else:
            matched += 1
            found = "success"
        status[qid] = max(status.get(qid, "success"), found, key=STATUS_RANK.index)
    line = f"Answers: {matched} of {len(wanted)} match the expected answers in `{plan['expected']}`"
    return line, problems, status


def fetch_answer_checks(plan, run_dir, answers, parts):
    """Writes <session>/answer-check.json, comparing each session's answers on the node."""
    env = [
        f"export {key}={q(value)}"
        for key, value in sorted(plan["env"].items())
        if key.startswith(("PIXI_", "RATTLER_"))
    ]
    me = q(str(Path(__file__).resolve()))
    remove = "" if plan.get("keep_answers") else " --remove-matching"
    steps = [
        f"pixi run python {me} compare --answers {q(str(answers / name / 'answers'))} "
        f"--expected {q(plan['expected'])}{remove} "
        f"> {q(str(run_dir / name / 'answer-check.json'))}"
        for name in parts
    ]
    script = "\n".join([*env, PIXI_PATH, f"cd {q(plan['checkout'])} || exit 1", *steps])
    result = node_sh(plan, script, minutes=30)
    if result.returncode != 0:
        say(
            f"the answer check failed on {plan['node']}: {result.stderr.strip()[-400:]}"
        )


def cmd_compare(args):
    found = compare_answers(args.answers, args.expected)
    print(json.dumps(found, indent=1), flush=True)
    if args.remove_matching:
        for key, problem in found.items():
            if problem is None:
                (Path(args.answers) / f"{key}.parquet").unlink(missing_ok=True)


# ---------------------------------------------------------------------------- command line


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="record and check the inputs")
    plan.add_argument("--branch", required=True, help="branch name for the reports")
    plan.add_argument(
        "--commit", help="the checkout must be at this commit (hash or prefix)"
    )
    plan.add_argument("--checkout", required=True, help="built Sirius checkout")
    plan.add_argument(
        "--data",
        required=True,
        help="dataset folder, one subfolder of Parquet files per table",
    )
    plan.add_argument(
        "--sf", required=True, type=int, help="scale factor of the dataset"
    )
    plan.add_argument(
        "--expected",
        required=True,
        help="folder with the expected answers q01.parquet to q22.parquet",
    )
    plan.add_argument(
        "--setup-sql", help="statements to run before the views, such as SET lines"
    )
    plan.add_argument(
        "--pre-sql",
        default=os.environ.get("SIRIUS_PRE_SQL"),
        help="engine settings, statements separated by ';', sent after the setup SQL "
        "(default: $SIRIUS_PRE_SQL, as performance_test.py takes it)",
    )
    plan.add_argument("--config", required=True, help="Sirius YAML config")
    plan.add_argument(
        "--spill-dir", help="spill folder; replaces @SPILL@ in the config"
    )
    plan.add_argument(
        "--env",
        action="append",
        metavar="KEY=VALUE",
        help="extra environment for gateway and ranks",
    )
    plan.add_argument("--node", required=True, help="the Slurm node to run on")
    plan.add_argument(
        "--launcher",
        choices=("slurm", "local"),
        default="slurm",
        help="slurm: one Slurm job per session on --node; local: the sessions run on "
        "this machine, which is --node (for a run inside a Slurm job that holds it)",
    )
    plan.add_argument("--partition", help="Slurm partition")
    plan.add_argument(
        "--time-limit", help="Slurm time limit of a session, as sbatch --time takes it"
    )
    plan.add_argument(
        "--statement-timeout",
        type=int,
        help="seconds before the gateway cancels a statement",
    )
    plan.add_argument(
        "--sessions",
        default="1-22",
        help="groups of queries separated by ';', each one job with new ranks, such as '1-8;9;10-22'",
    )
    plan.add_argument(
        "--runs", type=positive, default=2, help="runs of each query, 1 or more"
    )
    plan.add_argument(
        "--answers-dir",
        help="folder for the Parquet answers, which the node creates (default: the run folder)",
    )
    plan.add_argument(
        "--keep-answers",
        action="store_true",
        help="keep the Parquet answers that match (default: only wrong or unchecked ones stay)",
    )
    plan.add_argument(
        "--out", required=True, help="new run folder, visible on the node"
    )
    plan.set_defaults(run=cmd_plan)

    compare = sub.add_parser(
        "compare",
        help="compare a run's Parquet answers with the expected ones (needs duckdb)",
    )
    compare.add_argument(
        "--answers", required=True, help="folder of Q<n>-run<r>.parquet"
    )
    compare.add_argument("--expected", required=True, help="folder of qNN.parquet")
    compare.add_argument(
        "--remove-matching",
        action="store_true",
        help="delete the answers that match, after printing the results",
    )
    compare.set_defaults(run=cmd_compare)

    reference = sub.add_parser(
        "reference",
        help="write REF's manifest.json: its scale factor and query texts (needs duckdb)",
    )
    reference.add_argument("--expected", required=True, help="folder of qNN.parquet")
    reference.add_argument("--sf", required=True, type=int, help="their scale factor")
    reference.set_defaults(run=cmd_reference)

    for name, function, text in [
        ("preflight", cmd_preflight, "check tools, node, dataset and build"),
        ("full", cmd_full, "run the benchmark"),
        ("report", cmd_report, "print the results"),
    ]:
        step = sub.add_parser(name, help=text)
        step.add_argument("--out", required=True, help="the run folder given to `plan`")
        if name == "full":
            step.add_argument(
                "--dry-run",
                action="store_true",
                help="write the scripts, start nothing",
            )
        step.set_defaults(run=function)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
