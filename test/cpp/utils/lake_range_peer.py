# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Loopback-only, read-only S3-shaped peer. The parent owns all fixture bytes."""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def serve_object(self, body):
        # One atomic manifest read selects both an immutable file and its tag.
        state = json.loads(self.server.manifest.read_bytes())
        if urlsplit(self.path).path not in state["paths"]:
            self.send_error(404)
            return
        data = Path(state["file"]).read_bytes()
        tag = state["tag"]
        match = self.headers.get("If-Match")
        changed = match not in (None, "*", tag)
        rng = self.headers.get("Range", "")
        if not body or rng.startswith("bytes=-"):
            with self.server.probes.open("a") as out:
                print(self.command, rng, file=out)
        if (
            body
            and match
            and rng.startswith("bytes=")
            and not rng.startswith("bytes=-")
        ):
            status = 412 if changed else state.get("body_status", 206)
            with self.server.trace.open("a") as out:
                print(match, tag, status, rng, sep="\t", file=out)
            if status != 206:
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        if changed:
            self.send_response(412)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        lo, hi = 0, len(data) - 1
        if rng:
            try:
                unit, bounds = rng.split("=")
                a, b = bounds.split("-")
                if unit != "bytes" or (not a and not b):
                    raise ValueError()
                lo = int(a) if a else max(0, len(data) - int(b))
                hi = min(hi, int(b)) if a and b else hi
                if not 0 <= lo <= hi:
                    raise ValueError()
            except ValueError:
                self.send_error(416)
                return
        self.send_response(206 if rng else 200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(hi - lo + 1))
        if tag:
            self.send_header("ETag", tag)
        if rng:
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
        self.end_headers()
        if body:
            self.wfile.write(data[lo : hi + 1])

    def do_GET(self):
        self.serve_object(True)

    def do_HEAD(self):
        self.serve_object(False)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as service:
        service.manifest = Path(sys.argv[1])
        service.trace = service.manifest.with_suffix(".gets")
        service.probes = service.manifest.with_suffix(".probes")
        print(service.server_port, flush=True)
        service.serve_forever()
