#!/usr/bin/env python3
"""Summarizes a key-range split benchmark run by make_run_sql.sh.

Joins the client's output (labels, distributed query numbers, run times, answers) with the
workers' Sirius logs (`exchange: query K on worker W: sent ... received ...`, and with splits on
`distributed plan: query K on worker 0: <shape>`). Prints one row per query: cold and warm
seconds, GB sent across workers in the warm run (all workers, and the busiest one), the transfer
time that busiest worker needs at --link GB/s, the exchanges in the plan, and whether the answers
of the two arms match.

  summarize.py <client.txt> <worker log root> [--link 65]
"""
import argparse
import collections
import csv
import io
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument("client")
ap.add_argument("log_root")
ap.add_argument("--link", type=float, default=65.0, help="GB/s per worker")
args = ap.parse_args()

text = open(args.client, encoding="utf-8", errors="replace").read().replace("\r", "")
segments = []  # (output lines, seconds)
current = []
for line in text.split("\n"):
    m = re.match(r"Run Time \(s\): real ([\d.]+)", line)
    if m:
        segments.append((current, float(m.group(1))))
        current = []
    elif line.strip():
        current.append(line)

runs = {}  # (query, arm, run) -> {k, seconds, answer}
for i, (lines, _) in enumerate(segments):
    if not lines or lines[0] != "label,k" or len(lines) < 2 or i == 0:
        continue
    label, k = lines[1].rsplit(",", 1)
    query, arm, _, run = label.split()
    answer, seconds = segments[i - 1]
    runs[(query, arm, int(run))] = {"k": int(k), "seconds": seconds, "answer": answer}

traffic = collections.defaultdict(dict)  # k -> worker -> (sent, received)
shapes = {}
exchange_re = re.compile(
    r"exchange: query (\d+) on worker (\d+): sent ([\d.]+) GB in \d+ batches, received ([\d.]+) GB"
)
plan_re = re.compile(r"distributed plan: query (\d+) on worker 0: (\S+)")
splits = 0
for root, _, files in os.walk(args.log_root):
    for name in files:
        with open(os.path.join(root, name), encoding="utf-8", errors="replace") as f:
            for line in f:
                if m := exchange_re.search(line):
                    traffic[int(m.group(1))][int(m.group(2))] = (
                        float(m.group(3)),
                        float(m.group(4)),
                    )
                elif m := plan_re.search(line):
                    shapes[int(m.group(1))] = m.group(2)
                elif "split on key range" in line:
                    splits += 1


def normalized(lines):
    rows = []
    for row in csv.reader(io.StringIO("\n".join(lines[1:]))):
        out = []
        for field in row:
            try:
                out.append(f"{float(field):.6g}")
            except ValueError:
                out.append(field)
        rows.append(tuple(out))
    return sorted(rows)


def gb(run):
    workers = traffic.get(run["k"], {}) if run else {}
    total = sum(s for s, _ in workers.values())
    busiest = max((max(s, r) for s, r in workers.values()), default=0.0)
    return total, busiest


def order(q):
    return int(q[1:])


queries = sorted({q for q, _, _ in runs}, key=order)
print(
    f"workers seen in logs: {len({w for t in traffic.values() for w in t})}; "
    f"'split on key range' log lines: {splits}; link {args.link:g} GB/s per worker\n"
)
print(
    "| query | cold off s | cold on s | warm off s | warm on s | GB sent off | GB sent on "
    "| busiest worker GB off | on | transfer s off | on | exchanges in plan (on) | answers |"
)
print("|---|" + "---:|" * 11 + "---|")
totals = collections.Counter()
for q in queries:
    off_cold, on_cold = runs.get((q, "off", 1)), runs.get((q, "on", 1))
    off, on = runs.get((q, "off", 2)), runs.get((q, "on", 2))
    off_total, off_busy = gb(off)
    on_total, on_busy = gb(on)
    shape = shapes.get(on["k"], "") if on else ""
    exchanges = len(re.findall(r"X\d+/", shape)) if shape else "?"
    same = all(
        a and b and normalized(a["answer"]) == normalized(b["answer"])
        for a, b in ((off, on), (off_cold, on_cold))
    )
    cells = [
        off_cold["seconds"] if off_cold else float("nan"),
        on_cold["seconds"] if on_cold else float("nan"),
        off["seconds"] if off else float("nan"),
        on["seconds"] if on else float("nan"),
        off_total,
        on_total,
        off_busy,
        on_busy,
        off_busy / args.link,
        on_busy / args.link,
    ]
    for key, value in zip(
        [
            "cold_off",
            "cold_on",
            "warm_off",
            "warm_on",
            "gb_off",
            "gb_on",
            "busy_off",
            "busy_on",
            "xfer_off",
            "xfer_on",
        ],
        cells,
    ):
        totals[key] += value
    print(
        f"| {q} | "
        + " | ".join(f"{c:.3f}" for c in cells)
        + f" | {exchanges} | {'same' if same else 'DIFFER'} |"
    )
print(
    "| total | "
    + " | ".join(
        f"{totals[k]:.3f}"
        for k in [
            "cold_off",
            "cold_on",
            "warm_off",
            "warm_on",
            "gb_off",
            "gb_on",
            "busy_off",
            "busy_on",
            "xfer_off",
            "xfer_on",
        ]
    )
    + " | | |"
)
