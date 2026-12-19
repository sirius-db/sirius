#!/usr/bin/env python3
"""Small stand-ins for the foreground FE, CN and mysql commands. No query engine."""

import os
from pathlib import Path
import signal
import socket
import sys


def arg(name):
    return sys.argv[sys.argv.index(name) + 1]


def serve(port):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", int(port)))
        listener.listen()
        print(f"listening on {port}", flush=True)
        signal.pause()


if Path(sys.argv[0]).name == "mysql":
    sql = sys.stdin.read()
    if "SHOW PROC" in sql:
        print("<resultset>")
        for port in os.environ["FAKE_CN_PORTS"].split(","):
            print(
                '<row><field name="IP">127.0.0.1</field>'
                f'<field name="HeartbeatPort">{port}</field>'
                '<field name="Alive">true</field></row>'
            )
        print("</resultset>")
    elif "hang" in sql:
        signal.pause()
    elif "broken" in sql:
        sys.exit("ERROR 1105: simulated failure")
    else:
        print(f"<resultset><row><field>{os.getpid()}</field></row></resultset>")
elif "--heartbeat-port" in sys.argv:
    port = arg("--heartbeat-port")
    if port == os.getenv("FAIL_PORT"):
        sys.exit("failed CN")
    if "SIRIUS_CN_TRANSLATE_ONLY" in os.environ:
        sys.exit("survey mode leaked")
    print("sirius-engine thread ready", flush=True)
    serve(port)
else:
    if os.getenv("FAIL_FE"):
        sys.exit("failed FE")
    if os.getenv("HANG_FE"):
        signal.pause()
    conf = Path(__file__).resolve().parents[1] / "conf/fe.conf"
    for line in conf.read_text().splitlines():
        if line.startswith("query_port"):
            serve(line.split("=")[1])
