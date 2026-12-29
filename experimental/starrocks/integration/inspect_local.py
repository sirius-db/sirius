"""Read-only replay of the SQL, native journal, gates and reuse evidence."""

import argparse
import json
from pathlib import Path
import sys

from .evidence import Blocked
from .local_evidence import verify_abort, verify_run
from .local_wire import require


def inspect(run, *, require_fe_ack=False, expect_abort=None, legacy=False):
    manifest = json.loads((run / "manifest.json").read_text())
    verdict = json.loads((run / "results.json").read_text())
    require(verdict["case"] == manifest["case"], "mismatched result case")
    print(run.name, "original verdict", verdict)
    if expect_abort:
        require(verdict["status"] == "FAIL", "expected a failed control")
        trace = verify_abort(run, expect_abort, verdict["reason"], legacy=legacy)
        print(
            "verified expected disconnect", expect_abort, "original status remains FAIL"
        )
        print("failed query drained and retired", len(trace.accepted), "accepted")
    else:
        if not manifest.get("observer"):
            require(
                verdict["status"] == "BLOCKED",
                "original baseline did not block cleanly",
            )
        try:
            trace = verify_run(run, require_fe_ack=require_fe_ack, legacy=legacy)
        except Blocked:
            require(
                verdict["status"] == "BLOCKED",
                "missing evidence for original " + verdict["status"],
            )
            raise
        require(verdict["status"] == "PASS", "original run did not pass")
        print("DuckDB multiset matched", sum(trace.rows.values()), "rows")
        print("journal matched", trace.records, "records,", len(trace.rows), "batches")
    print("same CN and runtime opened the reuse probe")
    for member, report in trace.reports.items():
        print(member, "writes", report["sent"], "FE responses", report["responses"])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--raw",
        action="store_true",
        help="compatibility flag, raw replay is now mandatory",
    )
    cli.add_argument(
        "--legacy",
        action="store_true",
        help="explicitly replay a pre-gate archive without byte offsets",
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--require-fe-ack", action="store_true", help="also verify FE responses"
    )
    mode.add_argument(
        "--expect-abort",
        choices=["build", "scan"],
        help="verify an expected negative control",
    )
    cli.add_argument("runs", type=Path, nargs="+")
    args = cli.parse_args(argv)
    result = 0
    for run in args.runs:
        try:
            inspect(
                run.resolve(),
                require_fe_ack=args.require_fe_ack,
                expect_abort=args.expect_abort,
                legacy=args.legacy,
            )
        except Blocked as error:
            print(run.name, "BLOCKED", error, file=sys.stderr)
            result = result or 3
        except (
            AssertionError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            SyntaxError,
            IndexError,
        ) as error:
            print(run.name, "replay failed", error, file=sys.stderr)
            result = 1
    return result


if __name__ == "__main__":
    sys.exit(main())
