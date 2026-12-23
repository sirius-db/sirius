"""Tests of scripts/exchange_tune.py. No GPU and no second host."""

import contextlib
import io
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import exchange_tune as tune  # noqa: E402

# Stands in for sirius_unittest: more lanes are faster up to 8, and 16 fail.
FAKE_TEST = """#!/usr/bin/env python3
import os, sys, time
lanes = int(os.environ["SIRIUS_EXCHANGE_TCP_LANES"]) or 4
if lanes == 16:
    sys.exit("CUDA error")
time.sleep(0.3)
rate = min(lanes, 8) + 0.5
print(f"BANDWIDTH worker {os.environ['SIRIUS_EXCHANGE_WORKER']}: received 11.72 GB from 1 peers "
      f"in 0.20 s: {rate:.2f} GB/s ({lanes} TCP lanes, 8 frames per peer)")
"""


def result(gbps, cores=4.0):
    return {"gbps": gbps, "cores": cores, "lanes": 4}


class Choice(unittest.TestCase):
    def test_default_stays_when_as_fast(self):
        measured = {(0, 8): result(9.7), (4, 8): result(10.0), (8, 8): result(9.9)}
        self.assertEqual(tune.choose(measured), (0, 8))

    def test_fewest_lanes_close_to_the_fastest(self):
        measured = {
            (0, 8): result(9.0),
            (4, 8): result(9.0),
            (8, 8): result(11.6),
            (16, 8): result(11.8),
        }
        self.assertEqual(tune.choose(measured), (8, 8))

    def test_fewer_frames_before_fewer_lanes(self):
        measured = {
            (0, 8): result(5.0),
            (16, 8): result(10.0),
            (8, 16): result(10.0),
        }
        self.assertEqual(tune.choose(measured), (16, 8))

    def test_default_that_costs_more_cpu(self):
        # A g7e.4xlarge: 16 lanes by default, and 4 fill its network.
        measured = {(0, 8): result(6.0, 9.0), (4, 8): result(6.0, 3.0)}
        self.assertEqual(tune.choose(measured), (4, 8))

    def test_default_that_failed(self):
        self.assertEqual(tune.choose({(4, 8): result(6.0)}), (4, 8))

    def test_only_the_default_worked(self):
        self.assertEqual(tune.choose({(0, 8): result(6.0)}), (0, 8))

    def test_more_frames_only_with_few_remote_workers(self):
        self.assertEqual(tune.arms_for([2, 4], None, 3), [(0, 8), (2, 8), (4, 8)])
        self.assertIn((4, 16), tune.arms_for([2, 4], None, 2))
        self.assertEqual(tune.arms_for([2], [32], 7), [(0, 8), (2, 32)])

    def test_yaml_is_what_the_launchers_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "sirius.yaml").write_text(tune.yaml_for((6, 16)))
            done = subprocess.run(
                [sys.executable, SCRIPTS / "sirius_distributed_config.py"],
                cwd=tmp,
                env={"HOME": tmp},
                capture_output=True,
                text=True,
            )
        self.assertEqual(
            done.stdout.splitlines(),
            [
                "export SIRIUS_GATEWAY_EXCHANGE_TCP_LANES=${SIRIUS_GATEWAY_EXCHANGE_TCP_LANES:-6}",
                "export SIRIUS_GATEWAY_EXCHANGE_RECV_FRAMES_PER_PEER="
                "${SIRIUS_GATEWAY_EXCHANGE_RECV_FRAMES_PER_PEER:-16}",
            ],
        )


class Measuring(unittest.TestCase):
    def test_bandwidth_line(self):
        line = (
            "BANDWIDTH worker 0: received 11.72 GB from 3 peers in 1.93 s: 6.07 GB/s "
            "(16 TCP lanes, 16 frames per peer)"
        )
        self.assertEqual(
            tune.parse_bandwidth("noise\n" + line),
            {"seconds": 1.93, "gbps": 6.07, "lanes": 16},
        )
        other = tune.parse_bandwidth(line.replace("16 TCP lanes", "shared memory"))
        self.assertEqual(other["lanes"], 0)
        self.assertIsNone(tune.parse_bandwidth("All tests passed"))

    def test_busiest_stretch(self):
        # Idle for 2 s, 3 cores for 2 s, idle again.
        used = [0, 0, 0, 3, 6, 6, 6]
        self.assertEqual(tune.busiest(list(enumerate(used)), 2), 6)
        self.assertEqual(tune.busiest([], 2), 0)

    def test_enough_connections(self):
        self.assertEqual(tune.enough_connections({1: 1.2, 2: 2.4, 4: 6.0, 8: 6.1}), 4)

    def test_workers_of_imitated_hosts_share_the_gpus(self):
        found = [{"gpus": ["a"] * 4, "interface": "eth0"}] * 2
        placed = tune.place_workers(["local", "local"], found, None)
        self.assertEqual([gpu for _, gpu, _ in placed], [0, 1, 2, 3])
        placed = tune.place_workers(["a", "b"], found, None)
        self.assertEqual([gpu for _, gpu, _ in placed], [0, 1, 2, 3] * 2)
        with self.assertRaises(SystemExit):
            tune.place_workers(["a", "b"], found, 5)

    def test_a_host_without_a_build(self):
        with (
            self.assertRaisesRegex(SystemExit, "no /nonexistent: build it"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            tune.tune(["local,local", "--test", "/nonexistent"])

    def test_plain_tcp(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        rate = tune.time_tcp(["local", "local"], "127.0.0.1", port, 2, 0.3)
        self.assertGreater(rate, 0)


class WholeRun(unittest.TestCase):
    def test_recommends_the_fastest_and_survives_a_failure(self):
        host = {
            "name": "here",
            "machine": "box",
            "cpus": 8,
            "gpus": ["gpu", "gpu"],
            "gpu_processes": [],
            "interface": "lo",
            "speed": "",
            "mtu": "65536",
            "limits": {},
            "built": True,
        }
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp, "fake_test")
            fake.write_text(FAKE_TEST)
            fake.chmod(0o755)
            printed = io.StringIO()
            with (
                mock.patch.object(tune, "ask_facts", return_value=[host, host]),
                contextlib.redirect_stdout(printed),
            ):
                tune.tune(
                    ["local,local", "--rounds", "1", "--test", str(fake), "--out", tmp]
                )
        text = printed.getvalue()
        self.assertIn("16 lanes, 8 frames failed", text)
        self.assertIn("tcp_lanes: 8", text)
        self.assertNotIn("recv_frames_per_peer", text)
        self.assertIn("do not hold for a network", text)


if __name__ == "__main__":
    unittest.main()
