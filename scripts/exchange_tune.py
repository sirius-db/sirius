#!/usr/bin/env python3
"""Finds the exchange's TCP lane settings for a set of hosts, and says whether any are needed.

  scripts/exchange_tune.py <host>,<host>[,...]

Prints each host's CPUs, GPUs and network interface, times plain TCP between the first two hosts
with more and more connections, then runs the exchange's [nixl_bandwidth] test (every worker sends
to every other) with the default settings and with fixed lane counts, in rounds that alternate
them. It ends with the lines to add to sirius.yaml, or says that the defaults will do.

Needs a build (sirius_unittest) and this repository at the same path on every host, ssh without a
password, free GPUs, and open TCP ports between the hosts: --port and the next ones, one per worker.
"local,local" imitates two hosts on this one, half of its GPUs each: that shows what the CPUs
allow, and nothing about a network.
"""

import argparse
import json
import os
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "build/release/test/cpp/sirius_unittest"
# The engine's default receive frames per peer.
FRAMES = 8
# A setting this close to the fastest is as good: runs differ by a few percent.
CLOSE = 0.95
# The default is worth replacing when it takes this many times the CPU for the same speed.
COSTLY = 1.2
# TCP connections are enough when more of them add less than this.
FULL = 0.95


# ---- on one host -------------------------------------------------------------------------------


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def output(*command):
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout if done.returncode == 0 else ""


def facts(peer, interface, test):
    """This host as a dictionary. `peer` is an address of another host, or empty."""
    if not interface:
        route = output("ip", "route", "get", peer or "1.1.1.1").split()
        interface = route[route.index("dev") + 1] if "dev" in route else ""
    gpus = output("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
    busy = output("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader")
    network = f"/sys/class/net/{interface}"
    return {
        "name": socket.gethostname(),
        # The instance type on EC2, the server model elsewhere.
        "machine": read("/sys/class/dmi/id/product_name"),
        "cpus": len(os.sched_getaffinity(0)),
        "gpus": gpus.splitlines(),
        "gpu_processes": busy.split(),
        "interface": interface,
        "speed": read(f"{network}/speed"),
        "mtu": read(f"{network}/mtu"),
        "limits": allowance(interface),
        "built": os.access(test, os.X_OK),
    }


def allowance(interface):
    """How often EC2 held back this instance's traffic so far (ENA driver counters)."""
    counters = {}
    for line in output("ethtool", "-S", interface).splitlines():
        name, _, value = line.strip().partition(": ")
        if name in ("bw_in_allowance_exceeded", "bw_out_allowance_exceeded"):
            counters[name] = int(value)
    return counters


def busiest(samples, seconds):
    """The most CPU time used in any stretch of `seconds`, from (time, CPU time) samples.

    A worker connects before the transfer and waits after it, so its whole CPU time says little.
    """
    best, end = 0.0, 0
    for start, used in samples:
        while end < len(samples) - 1 and samples[end][0] - start < seconds:
            end += 1
        best = max(best, samples[end][1] - used)
    return best


def cpu_seconds(pid):
    fields = read(f"/proc/{pid}/stat").rpartition(")")[2].split()
    if not fields:
        return None
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def cpus_of(gpu):
    """The CPUs a cluster's worker on this GPU gets (node.cpus: auto)."""
    chosen = output(
        sys.executable, str(ROOT / "scripts/sirius_worker_cpus.py"), "auto", str(gpu)
    )
    return chosen.split()[1] if chosen else None


def worker(gpu, limit, test):
    """Runs one worker of the bandwidth test on this GPU; its settings are in the environment."""
    where = tempfile.mkdtemp(prefix="exchange-tune-")
    command = [test, "[nixl_bandwidth]"]
    cpus = cpus_of(gpu)
    if cpus:
        command = ["taskset", "-c", cpus, *command]
    env = dict(
        os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu)
    )
    samples = []
    try:
        # Sirius writes its log to ./log.
        with open(f"{where}/out", "w+") as out:
            process = subprocess.Popen(
                command, cwd=where, env=env, stdout=out, stderr=out
            )
            deadline = time.monotonic() + limit
            while process.poll() is None:
                now, used = time.monotonic(), cpu_seconds(process.pid)
                if used is not None:
                    samples.append((now, used))
                if now > deadline:
                    process.kill()
                    print(f"killed after {limit} s")
                time.sleep(0.1)
            out.seek(0)
            text = out.read()
        print(text)
        result = parse_bandwidth(text)
        if result and process.returncode == 0:
            result["cores"] = busiest(samples, result["seconds"]) / result["seconds"]
            print("RESULT " + json.dumps(result))
    finally:
        shutil.rmtree(where, ignore_errors=True)
    return 0


def parse_bandwidth(text):
    """The [nixl_bandwidth] line: BANDWIDTH worker 0: received 11.72 GB from 3 peers in 1.93 s:
    6.07 GB/s (16 TCP lanes, 16 frames per peer)."""
    for line in text.splitlines():
        if line.startswith("BANDWIDTH worker "):
            words = line.split()
            route = line.rpartition("(")[2].split(",")[0]
            return {
                "seconds": float(words[words.index("in") + 1]),
                "gbps": float(words[words.index("GB/s") - 1]),
                "lanes": int(route.split()[0]) if route.endswith("TCP lanes") else 0,
            }
    return None


def tcp_server(port, streams):
    """Takes `streams` connections and prints the GB/s they carry together."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("", port))
    listener.listen(streams)
    listener.settimeout(20)
    print("READY", flush=True)
    connections = [listener.accept()[0] for _ in range(streams)]
    start = time.monotonic()
    from_children, to_parent = os.pipe()
    for connection in connections:
        if os.fork() == 0:
            buffer, got = bytearray(4 << 20), 0
            connection.settimeout(20)
            try:
                while count := connection.recv_into(buffer):
                    got += count
            finally:
                os.write(to_parent, f"{got}\n".encode())
                os._exit(0)
    for _ in connections:
        os.wait()
    seconds = time.monotonic() - start
    os.close(to_parent)
    with os.fdopen(from_children) as counts:
        total = sum(int(line) for line in counts)
    print(f"RESULT {total / seconds / 1e9}", flush=True)
    return 0


def tcp_client(address, port, streams, seconds):
    for _ in range(streams):
        if os.fork() == 0:
            status = 1
            try:
                with socket.create_connection(
                    (address, port), timeout=20
                ) as connection:
                    data, end = bytes(4 << 20), time.monotonic() + seconds
                    while time.monotonic() < end:
                        connection.sendall(data)
                status = 0
            finally:
                os._exit(status)
    return max(os.waitstatus_to_exitcode(os.wait()[1]) for _ in range(streams))


# ---- from here, over all hosts -----------------------------------------------------------------


def on(host, *arguments, env=None):
    """This script with these arguments, started on `host`."""
    command = [str(Path(__file__).resolve()), *map(str, arguments)]
    settings = [f"{name}={value}" for name, value in (env or {}).items()]
    if host == "local":
        command = ["env", *settings, sys.executable, *command]
    else:
        remote = shlex.join(["env", *settings, "python3", *command])
        command = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            host,
            remote,
        ]
    return subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )


def result_of(text):
    for line in text.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    return None


def ask_facts(hosts, addresses, args):
    found = []
    for i, host in enumerate(hosts):
        peer = addresses[(i + 1) % len(hosts)]
        command = ["facts", "--peer", "" if host == "local" else peer]
        command += ["--interface", args.interface, "--test", args.test]
        text = on(host, *command).communicate()[0]
        result = result_of(text)
        if result is None:
            sys.exit(f"{host}: {text.strip()}")
        found.append(result)
    return found


def time_tcp(hosts, address, port, streams, seconds):
    """GB/s from the first host to the second over `streams` connections, or None."""
    server = on(hosts[1], "tcp-server", "--port", port, "--streams", streams)
    try:
        if server.stdout.readline().strip() != "READY":
            return None
        client = on(
            hosts[0],
            *("tcp-client", "--address", address, "--port", port),
            *("--streams", streams, "--seconds", seconds),
        )
        client.communicate()
        return result_of(server.communicate(timeout=60)[0])
    except subprocess.TimeoutExpired:
        return None
    finally:
        server.kill()


def run_arm(arm, workers, peers, args, log):
    """Runs every worker once. Returns the slowest worker's GB/s, cores per worker and lanes used."""
    lanes, frames = arm
    env = {
        "SIRIUS_EXCHANGE_PEERS": ",".join(peers),
        "SIRIUS_EXCHANGE_TCP_LANES": lanes,
        "SIRIUS_EXCHANGE_RECV_FRAMES_PER_PEER": frames,
        "SIRIUS_EXCHANGE_BW_BATCHES": max(1, args.batches // (len(workers) - 1)),
        # Only TCP is of interest here; with "local" even inside this host.
        "SIRIUS_EXCHANGE_MNNVL": "off",
        "SIRIUS_EXCHANGE_HOST_STAGING": "remote" if args.imitate else "auto",
        "UCX_TLS": "cuda_copy,cuda_ipc,tcp,self",
    }
    running = []
    for number, (host, gpu, interface) in enumerate(workers):
        mine = {"SIRIUS_EXCHANGE_WORKER": number, "UCX_NET_DEVICES": interface}
        running.append(
            on(
                host,
                *("worker", "--gpu", gpu, "--limit", args.limit, "--test", args.test),
                env={**env, **mine},
            )
        )
    texts = [""] * len(running)

    def collect(i):
        texts[i] = running[i].communicate()[0]

    readers = [threading.Thread(target=collect, args=(i,)) for i in range(len(running))]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join()
    for number, text in enumerate(texts):
        (log.parent / f"{log.name}.worker{number}.log").write_text(text)
    results = [result_of(text) for text in texts]
    if None in results:
        return None
    return {
        "gbps": min(r["gbps"] for r in results),
        "cores": statistics.mean(r["cores"] for r in results),
        "lanes": max(r["lanes"] for r in results),
    }


def arms_for(lanes, frames, remote_workers):
    """(lanes, frames) to try. Lanes 0 is the engine's own choice. More frames than the default only
    where a worker has one or two remote workers, whose frames together may not fill its lanes.
    """
    if not frames:
        frames = [FRAMES, 2 * FRAMES] if remote_workers <= 2 else [FRAMES]
    return [(0, FRAMES)] + [(n, f) for f in frames for n in lanes]


def choose(measured):
    """The arm to use, from {arm: its median result}: of the arms close to the fastest, the one with
    the fewest frames (GPU memory), then lanes (threads). The default (0, FRAMES) stays unless it is
    slower, or costs clearly more CPU."""
    fastest = max(result["gbps"] for result in measured.values())
    good = [arm for arm, r in measured.items() if r["gbps"] >= CLOSE * fastest]
    default = (0, FRAMES)
    fixed = [arm for arm in good if arm != default]
    best = min(fixed, key=lambda arm: (arm[1], arm[0])) if fixed else default
    if default in good and (
        best == default
        or measured[default]["cores"] <= COSTLY * measured[best]["cores"]
    ):
        return default
    return best


def yaml_for(arm):
    lanes, frames = arm
    lines = ["sirius:", "  distributed:", "    exchange:", f"      tcp_lanes: {lanes}"]
    if frames != FRAMES:
        lines.append(f"      recv_frames_per_peer: {frames}")
    return "\n".join(lines)


def enough_connections(rates):
    """The fewest connections close to the best rate, from {connections: GB/s}."""
    return min(n for n, rate in rates.items() if rate >= FULL * max(rates.values()))


def median_result(results):
    return {key: statistics.median(r[key] for r in results) for key in results[0]}


def counts(text):
    values = [int(part) for part in text.split(",")]
    if min(values) < 1:
        raise ValueError
    return values


def parse_arguments(arguments):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("hosts", help="names or addresses, separated by commas")
    parser.add_argument("--workers", type=int, help="per host (default: one per GPU)")
    parser.add_argument(
        "--interface", default="", help="default: the one that reaches the next host"
    )
    parser.add_argument("--lanes", type=counts, default=[2, 4, 8, 16])
    parser.add_argument("--frames", type=counts, help="receive frames per peer to try")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--batches",
        type=int,
        default=1200,
        help="40 MB batches each worker sends (default %(default)s; far fewer understate many lanes)",
    )
    parser.add_argument("--port", type=int, default=27000)
    parser.add_argument("--limit", type=int, default=180, help="seconds for one run")
    parser.add_argument("--test", default=str(TEST), help="the sirius_unittest to run")
    parser.add_argument("--out", help="folder for the logs of the workers")
    args = parser.parse_args(arguments)
    args.hosts = args.hosts.split(",")
    args.imitate = "local" in args.hosts
    if args.imitate and args.hosts != ["local"] * len(args.hosts):
        parser.error("use local for every host, or for none")
    if len(args.hosts) < 2:
        parser.error("give two hosts or more")
    return args


def place_workers(hosts, found, per_host):
    """(host, GPU, interface) of every worker. Hosts imitated on this one share its GPUs."""
    share = len(hosts) if hosts[0] == "local" else 1
    fewest = min(len(f["gpus"]) for f in found) // share
    per_host = per_host or fewest
    if not 1 <= per_host <= fewest:
        sys.exit(f"{per_host} workers per host, but {fewest} GPUs for each")
    return [
        (host, (i * per_host if share > 1 else 0) + gpu, f["interface"])
        for i, (host, f) in enumerate(zip(hosts, found))
        for gpu in range(per_host)
    ]


def tune(arguments):
    args = parse_arguments(arguments)
    try:
        addresses = [
            (
                "127.0.0.1"
                if host == "local"
                else socket.gethostbyname(host.split("@")[-1])
            )
            for host in args.hosts
        ]
    except OSError as error:
        sys.exit(f"cannot resolve {args.hosts}: {error}")
    found = ask_facts(args.hosts, addresses, args)
    print("Hosts")
    for host, f in zip(args.hosts, found):
        speed = (
            f"{int(f['speed']) / 1000:g} Gb/s"
            if f["speed"].isdigit()
            else "speed not reported"
        )
        print(
            f"  {f['name']} ({f['machine']}): {f['cpus']} CPUs, {len(f['gpus'])} GPUs, "
            f"{f['interface']} {speed}, MTU {f['mtu']}"
        )
        if not f["built"]:
            sys.exit(f"{host}: no {args.test}: build it with pixi run make")
        if f["gpu_processes"]:
            sys.exit(f"{host}: processes {', '.join(f['gpu_processes'])} use the GPUs")
        if args.imitate:
            break
    workers = place_workers(args.hosts, found, args.workers)
    per_host = len(workers) // len(args.hosts)

    if args.imitate:
        print("\nPlain TCP: not timed inside one host")
    else:
        print(f"\nPlain TCP, {args.hosts[0]} to {args.hosts[1]}")
        rates = {}
        for streams in (1, 2, 4, 8, 16, 32, 64):
            rate = time_tcp(args.hosts, addresses[1], args.port, streams, 3)
            if rate is None:
                sys.exit(
                    f"  no TCP connection to {addresses[1]}:{args.port}: is the port open?"
                )
            rates[streams] = rate
            print(f"  {streams:3} connections {rate:6.2f} GB/s", flush=True)
        print(
            f"  {enough_connections(rates)} connections reach the most this pair of hosts carries"
        )

    out = Path(args.out or time.strftime("exchange-tune-%Y%m%d-%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    peers = [f"{addresses[i // per_host]}:{args.port + i}" for i in range(len(workers))]
    remote_workers = len(workers) - (1 if args.imitate else per_host)
    arms = arms_for(args.lanes, args.frames, remote_workers)
    print(
        f"\nExchange, {len(workers)} workers, every worker to every other, "
        f"{len(arms)} settings, {args.rounds} rounds. Logs: {out}"
    )
    results = {arm: [] for arm in arms}
    failed = set()
    for round_number in range(1, args.rounds + 1):
        for lanes, frames in arms:
            if (lanes, frames) in failed:
                continue
            log = out / f"lanes{lanes}-frames{frames}.round{round_number}"
            result = run_arm((lanes, frames), workers, peers, args, log)
            if result is None or result["lanes"] == 0:
                failed.add((lanes, frames))
                why = "failed" if result is None else "did not use TCP lanes"
                print(
                    f"  {lanes or 'default'} lanes, {frames} frames {why}: {log}.*",
                    flush=True,
                )
            else:
                results[lanes, frames].append(result)
        print(f"  round {round_number} of {args.rounds} done", flush=True)

    measured = {
        arm: median_result(r) for arm, r in results.items() if r and arm not in failed
    }
    if not measured:
        sys.exit("no setting worked")
    print("\n  lanes          frames   GB/s per GPU   cores per worker")
    for arm, r in measured.items():
        lanes = f"default ({r['lanes']:g})" if arm[0] == 0 else str(arm[0])
        print(f"  {lanes:14} {arm[1]:6} {r['gbps']:14.2f} {r['cores']:18.1f}")
    if not args.imitate:
        after = ask_facts(args.hosts, addresses, args)
        for before, now in zip(found, after):
            held = {k: v - before["limits"].get(k, 0) for k, v in now["limits"].items()}
            if any(held.values()):
                print(f"\n  EC2 held back the traffic of {now['name']}: {held}")

    print()
    if (0, FRAMES) not in measured:
        print("The default settings did not work here.")
    arm = choose(measured)
    if arm == (0, FRAMES):
        print("No setting needed: the defaults are as good as any fixed count tried.")
    else:
        print(f"Better than the defaults here. Add to sirius.yaml:\n\n{yaml_for(arm)}")
    if args.imitate:
        print("\nOne host only: these numbers do not hold for a network.")
    return 0


def main():
    # A part of the work that tune() starts on a host.
    if sys.argv[1:2] and sys.argv[1] in ("facts", "worker", "tcp-server", "tcp-client"):
        part = argparse.ArgumentParser()
        part.add_argument("part")
        for name in ("--peer", "--interface", "--test", "--address"):
            part.add_argument(name, default="")
        part.add_argument("--seconds", type=float)
        for name in ("--gpu", "--limit", "--port", "--streams"):
            part.add_argument(name, type=int, default=0)
        args = part.parse_args()
        if args.part == "facts":
            print("RESULT " + json.dumps(facts(args.peer, args.interface, args.test)))
            return 0
        if args.part == "worker":
            return worker(args.gpu, args.limit, args.test)
        if args.part == "tcp-server":
            return tcp_server(args.port, args.streams)
        return tcp_client(args.address, args.port, args.streams, args.seconds)
    return tune(sys.argv[1:])


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    sys.exit(main())
