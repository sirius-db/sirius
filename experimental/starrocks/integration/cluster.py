"""Local FE and foreground CN processes belonging to one disposable run."""

import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
import uuid

from .oracle import mysql_rows


class Watchdog(TimeoutError):
    """A harness bound expired, not a query deadline."""


class QueryError(RuntimeError):
    """The MySQL client exited unsuccessfully."""


FE_PORTS = (
    "http_port",
    "rpc_port",
    "query_port",
    "edit_log_port",
    "cloud_native_meta_port",
    "https_port",
)
CN_PORTS = ("heartbeat-port", "thrift-port", "http-port", "brpc-port", "starlet-port")
HOST = "127.0.0.1"


def _owns_listener(process, port):
    # Do not route registration, queries or fault injection to a foreign listener
    # if another process won the race between preflight and bind.
    try:
        sockets = set()
        for fd in Path(f"/proc/{process.pid}/fd").iterdir():
            try:
                sockets.add(os.readlink(fd))
            except FileNotFoundError:
                continue  # A different connection closed during the scan.
        for table in ("tcp", "tcp6"):
            for line in Path(f"/proc/net/{table}").read_text().splitlines()[1:]:
                fields = line.split()
                if (
                    fields[3] == "0A"
                    and int(fields[1].split(":")[1], 16) == port
                    and f"socket:[{fields[9]}]" in sockets
                ):
                    return True
    except (FileNotFoundError, PermissionError):
        # /proc can become inaccessible during exec or exit. Never assume ownership.
        pass
    return False


def _group_alive(process):
    # Each command starts a new session. The leader may already be reaped
    # while a helper still owns a listener. Never target a reused leader PID.
    if process.poll() is None:
        return True
    pgid = process.pid
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    if Path(f"/proc/{pgid}").exists():
        raise RuntimeError(f"cannot verify original process group {pgid}")
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            state, _, group, session, *_ = path.read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError):
            continue
        if group == session == str(pgid) and state != "Z":
            return True
    return False


def _stop(process):
    for sig, timeout in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        if not _group_alive(process):
            return
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if not _group_alive(process):
                return
            time.sleep(0.02)
    raise subprocess.TimeoutExpired(process.args, timeout)


class Cluster:
    def __init__(
        self,
        run,
        fe,
        cn,
        mysql,
        base,
        limits,
        startup,
        *,
        local_gather=False,
        scan_bytes=None,
        observe_local=False,
        hold_root_eos=False,
    ):
        self.run, self.fe, self.cn, self.mysql = run, fe, cn, mysql
        self.local_gather, self.scan_bytes = local_gather, scan_bytes
        self.observe_local, self.hold_root_eos = observe_local, hold_root_eos
        self.limits, self.startup = limits, startup
        self.fe_ports = {name: base + 10 + i for i, name in enumerate(FE_PORTS)}
        self.cn_ports = {
            n: {name: base + n * 100 + i for i, name in enumerate(CN_PORTS)}
            for n in range(1, len(limits) + 1)
        }
        self.processes = []
        self._stopped = set()
        self.nodes = {}
        self.node_logs = {}

    def _start(self, command, cwd, env):
        with (cwd / "service.log").open("ab") as log:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.processes.append(process)
        (cwd / "service.pid").write_text(str(process.pid))
        return process

    def _prepare_fe(self):
        home = self.run / "fe"
        home.mkdir()
        for name in ("bin", "conf"):
            shutil.copytree(
                self.fe / name, home / name, ignore=shutil.ignore_patterns("*.pid")
            )
        for name in ("lib", "webroot", "hive-udf", "spark-dpp"):
            if (self.fe / name).exists():
                (home / name).symlink_to((self.fe / name).resolve())
        conf = home / "conf/fe.conf"
        settings = dict(
            self.fe_ports,
            meta_dir=home / "meta",
            frontend_address=HOST,
            priority_networks=HOST + "/32",
            LOG_DIR=home / "log",
            PID_DIR=home / "bin",
            arrow_flight_port=-1,
        )
        lines = [
            s
            for s in conf.read_text().splitlines()
            if s.partition("=")[0].strip() not in settings
        ]
        conf.write_text(
            "\n".join([*(f"{k} = {v}" for k, v in settings.items()), *lines]) + "\n"
        )
        return home

    def start_cn(self, n):
        home = self.run / f"cn-{n:02}"
        home.mkdir(exist_ok=True)
        if n in self.nodes:
            if self.nodes[n].poll() is None:
                raise RuntimeError(f"CN {n} is still running")
            home = home / f"restart-{len(self.processes)}"
            home.mkdir()
        self.node_logs[n] = home / "service.log"
        dumps = home / f"fragments-{len(self.processes)}"
        dumps.mkdir()
        config = home / "sirius.yaml"
        (home / "spill").mkdir(exist_ok=True)
        header = f"sirius:\n  max_concurrent_queries: {self.limits[n-1]}\n"
        if self.local_gather:
            header += (
                "  topology: {num_gpus: 1}\n"
                "  executor:\n    scan_manager: {num_threads: 4}\n"
                "  space:\n    gpu: [{device_id: 0, memory_capacity: 2Gi}]\n"
                "    host: [{numa_id: 0, memory_capacity: 4Gi}]\n"
            )
            if self.scan_bytes:
                header += (
                    f"  operator_params: {{scan_task_batch_size: {self.scan_bytes}}}\n"
                )
        else:
            header += (
                "  memory:\n"
                f"    gpu:\n      usage_limit_fraction: {0.8 / len(self.limits)}\n"
                "    host:\n      capacity_bytes: 2GB\n      initial_number_pools: 1\n"
                "    disk:\n      capacity_bytes: 2GB\n"
                f"      downgrade_root_dirs: {json.dumps(str(home / 'spill'))}\n"
            )
        config.write_text(header)
        env = dict(
            os.environ,
            SIRIUS_CN_DUMP_FRAGMENTS=str(dumps),
            RUST_LOG="info",
            NO_COLOR="1",
        )
        env.pop("SIRIUS_CN_TRANSLATE_ONLY", None)
        # A parent shell must never arm a gate on a baseline or unrelated CN.
        env.pop("SIRIUS_LOCAL_OBSERVER", None)
        env.pop("SIRIUS_HOLD_ROOT_EOS", None)
        env.pop("SIRIUS_TEST_FETCH_DELAY_MS", None)
        if self.local_gather:
            env.update(HOME=str(home), SIRIUS_TEST_FFI_CONFIG_SNAPSHOT="1")
        if self.observe_local:
            env["SIRIUS_LOCAL_OBSERVER"] = str(self.run)
            if self.hold_root_eos:
                env["SIRIUS_HOLD_ROOT_EOS"] = "1"
        command = [
            self.cn,
            "--bind-host",
            HOST,
            "--advertise-host",
            HOST,
            "--fe-host",
            HOST,
            "--fe-query-port",
            str(self.fe_ports["query_port"]),
            "--sirius-config",
            config,
        ]
        for name, port in self.cn_ports[n].items():
            command.extend([f"--{name}", str(port)])
        self.nodes[n] = self._start(command, home, env)

    def check_alive(self):
        for proc in (self.frontend, *self.nodes.values()):
            if proc.poll() is not None:
                raise RuntimeError(
                    f"{proc.args[0]} exited {proc.returncode}; see service.log"
                )

    def wait_ready(self, nodes=True):
        ready = ["sirius-engine thread ready"]
        if self.local_gather:
            ready.append("Sirius engine context initialized")
        end = time.monotonic() + self.startup
        last = "no owned listener"
        while time.monotonic() < end:
            self.check_alive()
            if self.owns_fe():
                try:
                    timeout = min(3, max(0.01, end - time.monotonic()))
                    if not nodes:
                        if self.query("SELECT 1", timeout):
                            return
                    else:
                        rows = self.query(
                            "SHOW PROC '/compute_nodes'", timeout, named=True
                        )
                        alive = {
                            (r["IP"], int(r["HeartbeatPort"]))
                            for r in rows
                            if r["Alive"].lower() == "true"
                        }
                        expected = {
                            (HOST, p["heartbeat-port"]) for p in self.cn_ports.values()
                        }
                        last = f"expected {expected}, got {alive}"
                        if (
                            alive == expected
                            and len(rows) == len(expected)
                            and all(
                                _owns_listener(proc, self.cn_ports[n]["heartbeat-port"])
                                and any(
                                    marker in self.node_logs[n].read_text()
                                    for marker in ready
                                )
                                for n, proc in self.nodes.items()
                            )
                        ):
                            return
                except (QueryError, Watchdog) as error:
                    last = str(error)
            time.sleep(0.1)
        raise Watchdog(f"{'CN' if nodes else 'FE'} readiness: {last}")

    def owns_fe(self):
        return self.frontend.poll() is None and _owns_listener(
            self.frontend, self.fe_ports["query_port"]
        )

    def __enter__(self):
        try:
            for ports in (self.fe_ports, *self.cn_ports.values()):
                for port in ports.values():
                    with socket.socket() as probe:
                        # A just-stopped FE may still have TCP connections in TIME_WAIT.
                        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                        probe.bind(("0.0.0.0", port))
            home = self._prepare_fe()
            env = dict(os.environ)
            if self.local_gather:
                env["HOME"] = str(home)
                for key in ("PID_DIR", "STARROCKS_HOME", "LD_LIBRARY_PATH"):
                    env.pop(key, None)
            self.frontend = self._start(
                [home / "bin/start_fe.sh", "--logconsole"], home, env
            )
            self.wait_ready(False)
            for n in self.cn_ports:
                self.start_cn(n)
            self.wait_ready()
            if self.local_gather:
                (self.run / "cn.maps").write_bytes(
                    Path(f"/proc/{self.nodes[1].pid}/maps").read_bytes()
                )
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        errors = []
        for process in reversed(self.processes):
            if process in self._stopped:
                continue
            try:
                _stop(process)
                self._stopped.add(process)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                errors.append(str(error))
        if errors:
            raise RuntimeError(f"cleanup failed: {errors}")

    def __exit__(self, *exc):
        try:
            if exc[0] is None:
                self.check_alive()
        finally:
            self.close()

    def query(self, sql, timeout, *, named=False, command=False):
        if not self.owns_fe():
            raise RuntimeError("FE exited or lost its listener")
        path = self.run / "queries" / uuid.uuid4().hex
        path.mkdir(parents=True)
        (path / "query.sql").write_text(sql)
        args = [
            self.mysql,
            "--no-defaults",
            "--protocol=TCP",
            "--host",
            HOST,
            "--port",
            str(self.fe_ports["query_port"]),
            "--user=root",
            "--skip-reconnect",
            "--comments",
            "--xml",
            "--default-character-set=utf8mb4",
        ]
        with (path / "query.sql").open() as stdin, (path / "result.xml").open(
            "w"
        ) as out, (path / "stderr.log").open("w") as err:
            proc = subprocess.Popen(
                args, stdin=stdin, stdout=out, stderr=err, start_new_session=True
            )
            try:
                status = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired as error:
                raise Watchdog(f"mysql watchdog: {path}") from error
            finally:
                _stop(proc)
        if status:
            raise QueryError(
                f"mysql exited {status}: {(path / 'stderr.log').read_text()}"
            )
        if not command:
            return mysql_rows((path / "result.xml").read_text(), named=named)
