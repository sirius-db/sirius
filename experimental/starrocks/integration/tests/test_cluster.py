from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

from experimental.starrocks.integration.cluster import (
    Cluster,
    QueryError,
    Watchdog,
    _group_alive,
)


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.fe = self.root / "package"
        (self.fe / "bin").mkdir(parents=True)
        (self.fe / "conf").mkdir()
        (self.fe / "conf/fe.conf").write_text("query_port = 9030\n")
        self.cn = self.root / "cn"
        self.mysql = self.root / "mysql"
        for path in (self.fe / "bin/start_fe.sh", self.cn, self.mysql):
            shutil.copyfile(Path(__file__).with_name("fake_service.py"), path)
            path.chmod(0o700)
        self.base = 25000
        env = patch.dict(
            os.environ,
            FAKE_CN_PORTS="25100,25200",
            SIRIUS_CN_TRANSLATE_ONLY="0",
        )
        env.start()
        self.addCleanup(env.stop)

    def cluster(self, name="run", timeout=5):
        run = self.root / name
        run.mkdir()
        return Cluster(run, self.fe, self.cn, self.mysql, self.base, [1, 2], timeout)

    def assert_stopped(self, cluster):
        self.assertTrue(cluster.processes)
        for process in cluster.processes:
            self.assertIsNotNone(process.poll())
        for port in (25012, 25100, 25200):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))

    def test_clients_isolated_and_errors_not_empty_results(self):
        with self.cluster() as cluster:
            with ThreadPoolExecutor(2) as pool:
                a, b = pool.map(lambda q: cluster.query(q, 2), ["first", "second"])
            self.assertNotEqual(a, b)
            with self.assertRaises(QueryError):
                cluster.query("broken", 2)
            with self.assertRaises(Watchdog):
                cluster.query("hang", 0.3)
            for i in (1, 2):
                config = (cluster.run / f"cn-{i:02}/sirius.yaml").read_text()
                self.assertIn(f"max_concurrent_queries: {i}", config)
        self.assert_stopped(cluster)
        self.assertEqual((self.fe / "conf/fe.conf").read_text(), "query_port = 9030\n")

    def test_partial_start_preserves_diagnostics_then_restarts(self):
        for i, failure in enumerate(({"FAIL_FE": "1"}, {"FAIL_PORT": "25200"})):
            cluster = self.cluster(f"bad{i}")
            with patch.dict(os.environ, failure), self.assertRaises(
                RuntimeError
            ), cluster:
                self.fail("accepted broken cluster")
            self.assert_stopped(cluster)
            self.assertTrue(
                any("failed" in p.read_text() for p in cluster.run.rglob("*.log"))
            )
        with self.cluster("again") as cluster:
            self.assertTrue(cluster.query("ok", 2))
        self.assert_stopped(cluster)

    def test_readiness_timeout_not_deadline(self):
        cluster = self.cluster(timeout=0.4)
        with patch.dict(os.environ, HANG_FE="1"), self.assertRaises(Watchdog), cluster:
            self.fail("accepted a hung FE")
        self.assert_stopped(cluster)

    def test_node_death_cannot_be_a_pass(self):
        cluster = self.cluster()
        with self.assertRaisesRegex(RuntimeError, "exited"), cluster:
            cluster.nodes[2].terminate()
            cluster.nodes[2].wait(timeout=3)
        self.assert_stopped(cluster)

    def test_helper_cannot_outlive_its_exited_session_leader(self):
        cluster = self.cluster()
        # Bind before forking so the leader's exit is a deterministic handoff.
        script = """
import os, signal, socket
sock = socket.socket()
sock.bind(('127.0.0.1', 0))
sock.listen()
print(sock.getsockname()[1], flush=True)
if not os.fork():
    signal.alarm(5)
    signal.pause()
"""
        leader = cluster._start([sys.executable, "-c", script], cluster.run, None)
        self.assertEqual(leader.wait(timeout=3), 0)
        port = int((cluster.run / "service.log").read_text())
        cluster.close()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
        with patch("os.killpg", side_effect=PermissionError):
            self.assertFalse(_group_alive(leader))
        with patch("os.killpg", return_value=None), patch.object(
            Path, "exists", return_value=True
        ):
            cluster.close()

    def test_wrong_registered_node_rejected(self):
        cluster = self.cluster(timeout=1)
        with patch.dict(os.environ, FAKE_CN_PORTS="25100,25500"), self.assertRaises(
            Watchdog
        ), cluster:
            self.fail("accepted wrong node")
        self.assert_stopped(cluster)

    def test_conflict_does_not_touch_existing_listener(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 25200))
            sock.listen()
            cluster = self.cluster()
            with self.assertRaises(OSError), cluster:
                self.fail("accepted conflicting ports")
            self.assertFalse(cluster.processes)
            self.assertEqual(sock.getsockname()[1], 25200)
