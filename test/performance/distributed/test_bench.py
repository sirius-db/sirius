# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""The parts of bench.py that run without Slurm or a GPU: inputs, SQL and the reports."""

import csv
import argparse
import contextlib
import importlib.util
import io
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import bench

HERE = Path(__file__).resolve().parent


def make_plan(out, queries=("Q1", "Q11"), runs=2, sf="30000"):
    return {
        "checkout": "/checkout",
        "data": "/data/scale-30000",
        "sf": sf,
        "node": "node-1",
        "config_label": "configs/sf10k-sf30k.yaml",
        "config_file": str(out / "config.yaml"),
        "setup_sql": str(HERE / "setup" / "footer_statistics.sql"),
        "queries": list(queries),
        "sessions": [list(queries)],
        "runs": runs,
        "expected": "/ref/scale-30000",
        "ranks": 4,
        "build": {"commit": "abc1234 msg", "head": "abc1234def", "branch": "main"},
        "out": str(out),
    }


def client_output(times, ready=4):
    """What the second client prints: a marker, its own time, then the COPY's time."""
    lines = []
    for (qid, run), seconds in times.items():
        lines += [
            "marker",
            f"{qid} run {run}",
            "Run Time (s): real 0.001 user 0.0 sys 0.0",
            f"Run Time (s): real {seconds:.3f} user 0.0 sys 0.0",
        ]
    lines += [f"rank{i},up,ready,1" for i in range(ready)]
    return "\n".join(lines) + "\n"


class InputTest(unittest.TestCase):
    def test_tpch_ids_take_ranges_and_lists(self):
        self.assertEqual(bench.tpch_ids("1-3,9"), ["Q1", "Q2", "Q3", "Q9"])

    def test_tpch_ids_refuse_a_query_outside_1_to_22(self):
        with self.assertRaises(ValueError):
            bench.tpch_ids("0-2")

    def test_tpch_ids_refuse_a_range_that_goes_down(self):
        with self.assertRaises(ValueError):
            bench.tpch_ids("1,22-2")

    def test_runs_take_1_or_more(self):
        self.assertEqual(bench.positive("1"), 1)
        for text in ("0", "-1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                bench.positive(text)

    def test_the_query_texts_end_as_duckdb_writes_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            bench.write_queries(Path(tmp) / "queries")
            q1 = (Path(tmp) / "queries" / "q1.sql").read_text()
            self.assertTrue(q1.endswith("l_linestatus;\n"), q1[-40:])
            self.assertEqual(len(list((Path(tmp) / "queries").iterdir())), 22)


# Short stand-ins for the texts that preflight writes to <out>/queries.
DUCKDB_Q1 = "SELECT l_returnflag, count(*) AS count_order\nFROM lineitem\nWHERE l_shipdate <= CAST('1998-09-02' AS date)\nGROUP BY l_returnflag;\n"
DUCKDB_Q11 = (
    "SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value FROM partsupp\n"
    "GROUP BY ps_partkey HAVING sum(ps_supplycost * ps_availqty) > (\n"
    "    SELECT sum(ps_supplycost * ps_availqty) * 0.0001000000 FROM partsupp)\n"
    "ORDER BY value DESC;\n"
)


def write_queries(out):
    (out / "queries").mkdir()
    (out / "queries" / "q1.sql").write_text(DUCKDB_Q1)
    (out / "queries" / "q11.sql").write_text(DUCKDB_Q11)


class SqlTest(unittest.TestCase):
    def test_each_run_of_a_query_writes_its_own_parquet_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plan = make_plan(out)
            write_queries(out)
            bench.write_sql(plan, out, ["Q1", "Q11"], out / "big" / "answers")
            body = (out / "run2.sql").read_text()
            for qid in ("Q1", "Q11"):
                for run in (1, 2):
                    self.assertIn(f"SELECT '{qid} run {run}' AS marker;", body)
                    self.assertIn(f"{out}/big/answers/{qid}-run{run}.parquet", body)
            # DuckDB writes the SF1 fraction as 0.0001000000; it becomes 0.0001 / SF.
            self.assertIn("* 0.000000003333 FROM", body)
            self.assertNotIn("0.0001000000", body)
            self.assertIn("CAST('1998-09-02' AS date)", body)
            views = (out / "run.sql").read_text()
            self.assertIn("SET parquet_footer_statistics = true;", views)
            self.assertIn("read_parquet('/data/scale-30000/lineitem/*.parquet')", views)

    def test_pre_sql_settings_follow_the_setup_sql_and_precede_the_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plan = make_plan(out)
            plan["pre_sql"] = "SET a = 1; SET b = 'x';"
            write_queries(out)
            bench.write_sql(plan, out, ["Q1"], out / "answers")
            lines = (out / "run.sql").read_text().splitlines()
            setup = lines.index("SET parquet_footer_statistics = true;")
            self.assertEqual(
                lines[setup + 1 : setup + 3], ["SET a = 1;", "SET b = 'x';"]
            )
            self.assertTrue(lines[setup + 3].startswith("CREATE OR REPLACE VIEW"))

    def test_a_query_without_its_text_stops_before_any_sql(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_queries(out)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(
                io.StringIO()
            ):
                bench.write_sql(make_plan(out), out, ["Q2"], out / "answers")
            self.assertFalse((out / "run2.sql").exists())


class ReportTest(unittest.TestCase):
    def run_report(self, times, rc="0", ready=4, answer_check=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        plan = make_plan(out)
        session = out / "full" / "s1"
        session.mkdir(parents=True)
        (out / "full" / "meta.json").write_text(
            json.dumps(
                {
                    "answers": str(out / "full"),
                    "parts": ["s1"],
                    "started": "2026-12-19T02:00:00",
                }
            )
        )
        if times is not None:
            (session / "client2.txt").write_text(client_output(times, ready))
            # Every answer that has a time is right: these tests are about the times.
            (session / "answer-check.json").write_text(
                json.dumps({f"{qid}-run{run}": None for qid, run in times})
                if answer_check is None
                else answer_check
            )
        (out / "full" / "rc").write_text(rc + "\n")
        with contextlib.redirect_stdout(io.StringIO()):
            ok = bench.report(plan)
        return ok, out

    def test_a_complete_run_passes_and_writes_the_performance_test_layout(self):
        times = {("Q1", 1): 2.0, ("Q1", 2): 1.5, ("Q11", 1): 3.0, ("Q11", 2): 2.5}
        ok, out = self.run_report(times)
        self.assertTrue(ok)
        with open(out / "csv" / "runtimes.csv", newline="") as file:
            rows = list(csv.reader(file))
        self.assertEqual(rows[0], ["engine", "query", "iteration", "runtime_s"])
        self.assertIn(["d-sirius", "q1", "0", "2.000000"], rows)
        self.assertIn(["d-sirius", "TOTAL", "0", "5.000000"], rows)
        self.assertIn(["d-sirius", "TOTAL", "1", "4.000000"], rows)
        metadata = json.loads((out / "metadata.json").read_text())
        self.assertEqual(metadata["runtime_file"], "csv/runtimes.csv")
        self.assertEqual(metadata["scale_factor"], 30000)
        self.assertEqual(metadata["commit"], "abc1234def")
        self.assertTrue(
            (out / "full" / "summary.md").read_text().startswith("# TPC-H full: PASS")
        )

    def test_a_missing_time_fails_the_run_and_is_nan_in_the_csv(self):
        ok, out = self.run_report({("Q1", 1): 2.0, ("Q1", 2): 1.5, ("Q11", 1): 3.0})
        self.assertFalse(ok)
        self.assertIn("d-sirius,q11,1,nan", (out / "csv" / "runtimes.csv").read_text())
        self.assertIn(
            "no time for Q11 run 2", (out / "full" / "summary.md").read_text()
        )

    def test_ranks_missing_at_the_end_fail_the_run(self):
        times = {("Q1", 1): 2.0, ("Q1", 2): 1.5, ("Q11", 1): 3.0, ("Q11", 2): 2.5}
        ok, out = self.run_report(times, ready=3)
        self.assertFalse(ok)
        self.assertIn("3 of 4 ranks", (out / "full" / "summary.md").read_text())

    def test_a_session_that_never_reached_the_client_still_reports_fail(self):
        # The job ended before its gateway was up: no client output at all.
        ok, out = self.run_report(None, rc="1")
        self.assertFalse(ok)
        summary = (out / "full" / "summary.md").read_text()
        self.assertTrue(summary.startswith("# TPC-H full: FAIL"))
        self.assertIn("exited with 1", summary)
        self.assertIn("d-sirius,q1,0,nan", (out / "csv" / "runtimes.csv").read_text())
        self.assertTrue((out / "metadata.json").is_file())

    def test_an_answer_check_that_died_on_the_node_still_reports_fail(self):
        # The shell's redirect creates answer-check.json before the compare runs, so a compare
        # that died leaves it empty or cut short.
        times = {("Q1", 1): 2.0, ("Q1", 2): 1.5, ("Q11", 1): 3.0, ("Q11", 2): 2.5}
        for text in ("", '{\n "Q1-run1": null,\n', "null"):
            with self.subTest(text=text):
                ok, out = self.run_report(times, answer_check=text)
                self.assertFalse(ok)
                summary = (out / "full" / "summary.md").read_text()
                self.assertTrue(summary.startswith("# TPC-H full: FAIL"))
                self.assertIn("s1: the answer check did not finish", summary)
                self.assertIn("Q1 run 1: answer not checked", summary)
                self.assertTrue((out / "csv" / "runtimes.csv").is_file())


class SessionScriptTest(unittest.TestCase):
    def test_paths_with_spaces_and_quotes_give_a_valid_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run 'a' $x"
            run_dir.mkdir()
            plan = make_plan(Path(tmp))
            plan.update(
                checkout="/scratch/check out's",
                spill_dir="/scratch/spill 1",
                env={"PIXI_HOME": "/opt/pixi 0.84"},
                partition="part",
                time_limit="00:30:00",
                statement_timeout=300,
            )
            script = bench.session_script(plan, run_dir)
            (run_dir / "session.sh").write_text(script)
            check = subprocess.run(
                ["bash", "-n", str(run_dir / "session.sh")],
                capture_output=True,
                text=True,
            )
            self.assertEqual(check.returncode, 0, check.stderr)
            sbatch = next(
                line for line in script.splitlines() if line.startswith("job=$(sbatch")
            )
            words = shlex.split(sbatch[len("job=$(") : sbatch.index(") ||")])
            self.assertEqual(words[words.index("-w") + 1], "node-1")
            self.assertIn("--time=00:30:00", words)
            inner = words[words.index("--wrap") + 1]
            self.assertIn("cd '/scratch/check out'\"'\"'s'", inner)
            self.assertIn("exec bash scripts/sirius_slurm.sbatch", inner)
            self.assertIn(f"{shlex.quote(str(run_dir))}/heartbeat", inner)
            check = subprocess.run(
                ["sh", "-n", "-c", inner], capture_output=True, text=True
            )
            self.assertEqual(check.returncode, 0, check.stderr)

    @staticmethod
    def kill_runner(session, runner):
        runner.kill()
        runner.wait()  # a zombie still answers kill -0

    def start_session(self, tmp, plan, run_dir, home, bin_dir, started):
        """Runs session.sh under a stand-in runner; returns both once `started` exists."""
        (run_dir / "session.sh").write_text(bench.session_script(plan, run_dir))
        runner = subprocess.Popen(["sleep", "60"])
        self.addCleanup(lambda: (runner.kill(), runner.wait()))
        env = dict(
            os.environ,
            PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            HOME=str(home),
            **{bench.RUNNER_ENV: str(runner.pid)},
        )
        session = subprocess.Popen(
            ["bash", str(run_dir / "session.sh")],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,  # the heartbeat's last sleep outlives the session
        )
        self.addCleanup(lambda: (session.kill(), session.wait()))
        for _ in range(100):
            if started.is_file():
                break
            subprocess.run(["sleep", "0.1"])
        subprocess.run(["sleep", "0.5"])
        return session, runner

    def slurm_session(self, tmp, stop):
        run_dir, home, bin_dir = tmp / "s1", tmp / "home", tmp / "bin"
        for folder in (run_dir, home / ".sirius" / "gateways" / "42", bin_dir):
            folder.mkdir(parents=True)
        (home / ".sirius" / "gateways" / "42" / "gateway.conf").write_text("x\n")
        fakes = {
            "sbatch": "echo 42",
            "squeue": f"[ -e {tmp}/cancelled ] || echo RUNNING",
            "scancel": f"touch {tmp}/cancelled",
            "srun": "exec sleep 60",
        }
        for name, body in fakes.items():
            (bin_dir / name).write_text(f"#!/bin/sh\n{body}\n")
            (bin_dir / name).chmod(0o755)
        plan = make_plan(tmp)
        plan.update(
            spill_dir=None,
            env={},
            partition=None,
            time_limit=None,
            statement_timeout=None,
        )
        session, runner = self.start_session(
            tmp, plan, run_dir, home, bin_dir, run_dir / "job.id"
        )
        stop(session, runner)
        self.assertEqual(session.wait(timeout=20), 143)
        self.assertTrue((tmp / "cancelled").exists())
        self.assertTrue((run_dir / "heartbeat").exists())

    def test_a_stopped_session_cancels_its_job(self):
        """SIGTERM while the queries run: the session cancels the job and stops at once."""
        with tempfile.TemporaryDirectory() as tmp:
            self.slurm_session(Path(tmp), lambda session, runner: session.terminate())

    def test_a_session_whose_runner_is_gone_cancels_its_job(self):
        """SIGKILL of the runner alone: the session sees it at its next heartbeat."""
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            bench, "HEARTBEAT_EVERY", 1
        ):
            self.slurm_session(Path(tmp), self.kill_runner)

    def start_local_session(self, tmp, pixi):
        run_dir, home, bin_dir = tmp / "s1", tmp / "home", tmp / "bin"
        checkout = tmp / "checkout"
        for folder in (run_dir, home, bin_dir, checkout / "scripts"):
            folder.mkdir(parents=True)
        gateway = (
            "import os, socket, time\n"
            "s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen()\n"
            "state = os.path.expanduser('~/.sirius/gateways/' + os.environ['SIRIUS_CLUSTER'])\n"
            "os.makedirs(state)\n"
            "open(state + '/gateway.conf', 'w').write('gateway=127.0.0.1:%d\\n' % s.getsockname()[1])\n"
            f"open('{tmp}/gateway.pid', 'w').write(str(os.getpid()))\n"
            "time.sleep(60)\n"
        )
        scripts = checkout / "scripts"
        fakes = {
            scripts / "sirius_gateway.sh": f"exec python3 -c {shlex.quote(gateway)}",
            scripts / "sirius_node.sh": f"echo $$ > {tmp}/node.pid; exec sleep 60",
            bin_dir / "pixi": pixi,
        }
        for path, body in fakes.items():
            path.write_text(f"#!/bin/sh\n{body}\n")
            path.chmod(0o755)
        for name in ("run.sql", "status.sql", "client2.sh"):
            (run_dir / name).touch()
        plan = make_plan(tmp)
        plan.update(
            checkout=str(checkout),
            launcher="local",
            spill_dir=str(tmp / "spill"),
            env={},
            statement_timeout=None,
        )
        return self.start_session(tmp, plan, run_dir, home, bin_dir, tmp / "node.pid")

    def check_local_session_ended(self, tmp, session, code):
        self.assertEqual(session.wait(timeout=20), code)
        self.assertTrue((tmp / "spill").is_dir())
        for name in ("gateway.pid", "node.pid"):
            pid = int((tmp / name).read_text())
            with self.assertRaises(ProcessLookupError, msg=name):
                os.kill(pid, 0)
        gateways = tmp / "home" / ".sirius" / "gateways"
        self.assertEqual(list(gateways.iterdir()), [])

    def local_session(self, tmp, stop):
        session, runner = self.start_local_session(
            tmp, '[ "$1" = shell-hook ] || exec sleep 60'
        )
        stop(session, runner)
        self.check_local_session_ended(tmp, session, 143)

    def test_a_local_session_ends_with_the_exit_code_of_the_clients(self):
        """The activation scripts read unset variables, and the hook sources pixi_activate.sh
        into the session: neither may end it or change its exit code."""
        activate = HERE.parents[2] / "scripts" / "pixi_activate.sh"
        for code in (0, 3):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as tmp:
                hook = f'export CONDA_PREFIX={tmp}; : "$UNSET_1"; . {activate}; : "$UNSET_2"'
                session, _ = self.start_local_session(
                    Path(tmp),
                    f'[ "$1" = shell-hook ] || exit {code}\necho {shlex.quote(hook)}',
                )
                self.check_local_session_ended(Path(tmp), session, code)

    def test_a_stopped_local_session_stops_its_gateway_and_ranks(self):
        """--launcher local: SIGTERM while the queries run stops the gateway and the ranks
        this machine started, and removes the gateway's folder."""
        with tempfile.TemporaryDirectory() as tmp:
            self.local_session(Path(tmp), lambda session, runner: session.terminate())

    def test_a_local_session_whose_runner_is_gone_stops(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            bench, "HEARTBEAT_EVERY", 1
        ):
            self.local_session(Path(tmp), self.kill_runner)

    def test_the_job_starts_the_ranks_in_the_checkout(self):
        """Only the watchdog runs in the background; mkdir and cd come first, in the job's shell."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            checkout, run_dir = tmp / "check out", tmp / "s1"
            (checkout / "scripts").mkdir(parents=True)
            run_dir.mkdir()
            (checkout / "scripts" / "sirius_slurm.sbatch").write_text(
                f"pwd > {shlex.quote(str(tmp / 'where'))}\n"
            )
            plan = make_plan(tmp)
            plan.update(
                checkout=str(checkout),
                spill_dir=str(tmp / "spill"),
                env={},
                partition=None,
                time_limit=None,
                statement_timeout=None,
            )
            script = bench.session_script(plan, run_dir)
            sbatch = next(
                line for line in script.splitlines() if line.startswith("job=$(sbatch")
            )
            words = shlex.split(sbatch[len("job=$(") : sbatch.index(") ||")])
            inner = words[words.index("--wrap") + 1]
            job = subprocess.Popen(["sh", "-c", inner], cwd=tmp, start_new_session=True)
            self.addCleanup(os.killpg, job.pid, signal.SIGKILL)
            self.assertEqual(job.wait(timeout=10), 0)
            self.assertEqual((tmp / "where").read_text().strip(), str(checkout))
            self.assertTrue((tmp / "spill").is_dir())


class AnswerCheckTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.plan = make_plan(self.out, runs=1)
        (self.out / "s1").mkdir()

    def check(self, results):
        (self.out / "s1" / "answer-check.json").write_text(json.dumps(results))
        return bench.check_answers(self.plan, self.out, ["s1"])

    def test_answers_without_differences_match(self):
        line, problems, status = self.check({"Q1-run1": None, "Q11-run1": None})
        self.assertEqual(problems, [])
        self.assertEqual(status, {"Q1": "success", "Q11": "success"})
        self.assertIn("2 of 2 match the expected answers in `/ref/scale-30000`", line)

    def test_a_difference_is_a_wrong_answer(self):
        _, problems, status = self.check(
            {"Q1-run1": None, "Q11-run1": "9365097 rows, expected 9365098"}
        )
        self.assertEqual(status["Q11"], "validation")
        self.assertEqual(
            problems, ["Q11 run 1: wrong answer: 9365097 rows, expected 9365098"]
        )

    def test_an_answer_the_node_did_not_compare_is_a_problem(self):
        _, problems, status = self.check({"Q1-run1": None})
        self.assertEqual(problems, ["Q11 run 1: answer not checked"])
        self.assertEqual(status["Q11"], "error")

    def test_a_missing_expected_answer_is_not_checked_rather_than_wrong(self):
        _, problems, status = self.check(
            {"Q1-run1": None, "Q11-run1": "no expected answer q11.parquet"}
        )
        self.assertEqual(
            problems, ["Q11 run 1: answer not checked: no expected answer q11.parquet"]
        )
        self.assertEqual(status["Q11"], "error")

    def test_the_worst_run_sets_the_status_of_a_query(self):
        self.plan["runs"] = 2
        _, _, status = self.check(
            {"Q1-run1": None, "Q1-run2": "1 of 4 rows differ", "Q11-run1": None}
        )
        self.assertEqual(status, {"Q1": "validation", "Q11": "error"})

    def test_a_wrong_answer_fails_the_report(self):
        session = self.out / "full" / "s1"
        session.mkdir(parents=True)
        times = {("Q1", 1): 2.0, ("Q11", 1): 3.0}
        (session / "client2.txt").write_text(client_output(times))
        (session / "answer-check.json").write_text(
            json.dumps(
                {
                    "Q1-run1": None,
                    "Q11-run1": "1 of 9 rows differ, the first at sorted row 4",
                }
            )
        )
        (self.out / "full" / "meta.json").write_text(
            json.dumps(
                {"answers": "/a", "parts": ["s1"], "started": "2026-12-19T02:00:00"}
            )
        )
        (self.out / "full" / "rc").write_text("0\n")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(bench.report(self.plan))
        summary = (self.out / "full" / "summary.md").read_text()
        self.assertTrue(summary.startswith("# TPC-H full: FAIL"))
        self.assertIn("1 of 2 match", summary)
        self.assertIn("Q11 run 1: wrong answer", summary)
        with open(self.out / "validation.csv", newline="") as file:
            self.assertEqual(
                list(csv.reader(file)),
                [["query", "status"], ["Q1", "success"], ["Q11", "validation"]],
            )


@unittest.skipUnless(importlib.util.find_spec("duckdb"), "needs duckdb")
class CompareAnswersTest(unittest.TestCase):
    def test_each_run_answer_is_compared_with_its_expected_file(self):
        import duckdb

        with tempfile.TemporaryDirectory() as tmp:
            answers, expected = Path(tmp) / "answers", Path(tmp) / "expected"
            answers.mkdir()
            expected.mkdir()
            con = duckdb.connect()

            def write(path, rows):
                con.execute(
                    f"COPY (SELECT * FROM (VALUES {rows}) t(l_orderkey, revenue, o_orderdate)) TO '{path}'"
                )

            # Q3: another order among those tied with the last row on (revenue, o_orderdate) is
            # a correct answer; a wrong order in a row before the tie is not.
            write(
                expected / "q03.parquet",
                "(7, 600000.0, DATE '1995-01-01'), "
                "(15723769511, 503732.3318, DATE '1995-02-25')",
            )
            write(
                answers / "Q3-run1.parquet",
                "(7, 600000.0, DATE '1995-01-01'), "
                "(32903638691, 503732.3318, DATE '1995-02-25')",
            )
            write(
                answers / "Q3-run2.parquet",
                "(8, 600000.0, DATE '1995-01-01'), "
                "(15723769511, 503732.3318, DATE '1995-02-25')",
            )
            # Q5 has no tie rule: a different key is a wrong answer.
            write(expected / "q05.parquet", "(1, 2.0, DATE '1995-02-25')")
            write(answers / "Q5-run1.parquet", "(2, 2.0, DATE '1995-02-25')")
            write(answers / "Q7-run1.parquet", "(1, 2.0, DATE '1995-02-25')")
            found = bench.compare_answers(answers, expected)
            self.assertIsNone(found["Q3-run1"])
            self.assertIn("1 of 1 rows differ", found["Q3-run2"])
            self.assertIn("1 of 1 rows differ", found["Q5-run1"])
            self.assertEqual(found["Q7-run1"], "no expected answer q07.parquet")

            args = argparse.Namespace(
                answers=str(answers), expected=str(expected), remove_matching=True
            )
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                bench.cmd_compare(args)
            self.assertEqual(json.loads(printed.getvalue()), found)
            self.assertEqual(
                sorted(p.name for p in answers.iterdir()),
                ["Q3-run2.parquet", "Q5-run1.parquet", "Q7-run1.parquet"],
            )


@unittest.skipUnless(importlib.util.find_spec("duckdb"), "needs duckdb")
class CountSuppliersTest(unittest.TestCase):
    def test_the_suppliers_of_a_dataset_are_counted(self):
        import duckdb

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "scale 1's"
            (data / "supplier").mkdir(parents=True)
            target = str(data / "supplier" / "1.parquet").replace("'", "''")
            duckdb.connect().execute(f"COPY (FROM range(7)) TO '{target}'")
            count = subprocess.run(
                [sys.executable, "-c", bench.COUNT_SUPPLIERS, str(data)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(count.stdout, "SUPPLIERS=7\n", count.stderr)


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        (self.out / "queries").mkdir()
        for n in range(1, 23):
            (self.out / "queries" / f"q{n}.sql").write_text(f"SELECT {n}")
        self.plan = make_plan(self.out)

    def manifest(self, sf=30000, folder=None):
        fingerprint = bench.reference_fingerprint(sf, folder or self.out / "queries")
        return json.dumps({"fingerprint": fingerprint, "labels": []})

    def test_a_manifest_of_this_scale_and_these_texts_fits(self):
        self.assertEqual(bench.reference_problems(self.plan, self.manifest()), [])

    def test_a_manifest_of_another_scale_is_refused(self):
        problems = bench.reference_problems(self.plan, self.manifest(sf=10000))
        self.assertEqual(len(problems), 1)
        self.assertIn("it says SF 10000, this run is SF 30000", problems[0])

    def test_a_manifest_of_other_query_texts_is_refused(self):
        other = self.out / "other"
        other.mkdir()
        for n in range(1, 23):
            (other / f"q{n}.sql").write_text(f"SELECT {n} + 1")
        problems = bench.reference_problems(self.plan, self.manifest(folder=other))
        self.assertIn("queries_sha256 differ", problems[0])

    def test_no_manifest_names_the_command_that_writes_it(self):
        problems = bench.reference_problems(self.plan, None)
        self.assertIn(
            "bench.py reference --expected /ref/scale-30000 --sf 30000", problems[0]
        )

    @unittest.skipUnless(importlib.util.find_spec("duckdb"), "needs duckdb")
    def test_the_reference_command_writes_what_preflight_accepts(self):
        import duckdb

        ref = self.out / "ref"
        ref.mkdir()
        con = duckdb.connect()
        for n in range(1, 23):
            con.execute(f"COPY (SELECT {n} AS x) TO '{ref}/q{n:02d}.parquet'")
        bench.write_queries(self.out / "queries")
        with contextlib.redirect_stdout(io.StringIO()):
            bench.cmd_reference(argparse.Namespace(expected=str(ref), sf=30000))
        manifest = (ref / "manifest.json").read_text()
        self.assertEqual(json.loads(manifest)["fingerprint"]["sf"], 30000)
        self.assertEqual(bench.reference_problems(self.plan, manifest), [])


class WorkerLogTest(unittest.TestCase):
    def test_exchange_paths_are_counted_from_the_worker_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "s1" / "worker-logs" / "node-9500"
            logs.mkdir(parents=True)
            # The line of src/exchange/nixl_fabric.cpp on main.
            (logs / "sirius.log").write_text(
                "[info] exchange: worker 0 (GPU 0) -> worker 1 (GPU 1, NVLink domain 7): "
                "NIXL over the NVLink fabric\n"
            )
            paths = bench.scan_rank_logs(Path(tmp), ["s1"])
            self.assertEqual(dict(paths), {"NIXL over the NVLink fabric": 1})


if __name__ == "__main__":
    unittest.main()
