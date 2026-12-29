#!/usr/bin/env python3
"""Foreground Linux gate server for one instrumented local Gather query."""

import json
import os
from pathlib import Path
import selectors
import socket
import struct
import sys
import time

# The adapter is an executable launched with the private run as cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experimental.starrocks.integration.local_trace import (
    Observation,
    records,
    validate_manifest,
)
from experimental.starrocks.integration.local_wire import require


def caught_up(run, src):
    """A partial record or a concurrent append invalidates this snapshot."""
    size = os.fstat(src.fileno()).st_size
    require(size >= src.tell(), "native journal truncated")
    require(not (run / "observer.failed").exists(), "lost native observation")
    return size == src.tell()


def answer_gate(run, src, status, conn, message, gates):
    action = status.gate_action(message)
    # Recheck after evaluating the prerequisites. Only native synchronization
    # can make the last check and socket write atomic with window closure.
    if action == "wait" or not caught_up(run, src):
        return False
    if action == "disconnect":
        print("injected disconnect", message, file=gates, flush=True)
        raise RuntimeError(f"injected disconnect at {message[0]}")
    conn.sendall(b"+")
    status.acknowledge(message)
    print("ack", message, "after raw record", status.records, file=gates, flush=True)
    return True


def serve(run):
    manifest = json.loads((run / "manifest.json").read_text())
    validate_manifest(manifest)
    require(Path.cwd() == run, "expected harness run directory")
    pid = int((run / "cn-01/service.pid").read_text())
    deadline = time.monotonic() + manifest["watchdog"] - 1
    expected_rows = len(json.loads((run / "oracle/A.json").read_text()))
    pending = {}
    with (
        (run / "events.log").open("x") as out,
        (run / "observer.raw").open("x+b") as src,
        (run / "gates.log").open("x") as gates,
        socket.socket(socket.AF_UNIX) as server,
        selectors.DefaultSelector() as poll,
    ):
        server.bind("gate.sock")
        status = Observation(run, manifest, out, expected_rows=expected_rows)
        try:
            server.listen(2)
            poll.register(server, selectors.EVENT_READ)
            (run / "observer-ready").touch(exist_ok=False)
            while time.monotonic() < deadline:
                require(Path(f"/proc/{pid}").exists(), "CN exited")
                for key, _ in poll.select(0.01):
                    if key.fileobj is server:
                        conn, _ = server.accept()
                        pending[conn] = b""
                        peer = struct.unpack(
                            "3i",
                            conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12),
                        )
                        require(peer[:2] == (pid, os.getuid()), "unexpected gate peer")
                        conn.settimeout(1)
                        poll.register(conn, selectors.EVENT_READ)
                    else:
                        conn = key.fileobj
                        chunk = conn.recv(256)
                        require(
                            chunk and len(pending[conn]) + len(chunk) <= 256,
                            "gate disconnected or oversized request",
                        )
                        pending[conn] += chunk

                # Consume only complete records, including across partial UTF-8 writes.
                while True:
                    offset = src.tell()
                    line = src.readline()
                    if not line.endswith(b"\n"):
                        src.seek(offset)
                        break
                    [record] = records(line)
                    status.consume(record)

                if not caught_up(run, src):
                    continue
                for conn, request in list(pending.items()):
                    if not request.endswith(b"\n"):
                        continue
                    require(request.count(b"\n") == 1, "multiple gate requests")
                    message = request.decode().split()
                    if not answer_gate(run, src, status, conn, message, gates):
                        continue
                    poll.unregister(conn)
                    conn.close()
                    del pending[conn]
                if (run / "clients-done").exists() and not pending and not line:
                    # The native failure marker can race the last read and client exit.
                    if not caught_up(run, src):
                        continue
                    if not status.records:
                        # An uninstrumented CN supplied no milestones. The harness
                        # classifies an empty trace as BLOCKED.
                        return
                    if status.complete():
                        status.validate(expected_rows)
                        return
            raise TimeoutError("observer deadline")
        finally:
            for conn in pending:
                conn.close()
            (run / "gate.sock").unlink(missing_ok=True)
            # The failed SQL client may return while we publish the snapshot.
            snapshot = run / "observations.tmp"
            snapshot.write_text(
                json.dumps(dict(status.summary(), journal_bytes=src.tell()), indent=2)
            )
            snapshot.replace(run / "observations.json")


if __name__ == "__main__":
    serve(Path(sys.argv[1]).resolve())
