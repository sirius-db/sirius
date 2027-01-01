# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Loopback-only, read-only S3-shaped peer. The parent owns all fixture bytes."""

import json
import os
import resource
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

WARMUP_XML = (
    b'<?xml version="1.0" encoding="UTF-8"?>'
    b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
    b"<IsTruncated>false</IsTruncated><KeyCount>0</KeyCount></ListBucketResult>"
)
WRITE_SLICE_BYTES = 65536


class PeerServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 4096


def allowed_buckets(paths):
    buckets = set()
    for entry in paths:
        parts = entry.strip("/").split("/", 1)
        if len(parts) == 2 and parts[0]:
            buckets.add("/" + parts[0])
    return buckets


def is_ascii_digits(token: str) -> bool:
    return bool(token) and token.isascii() and token.isdigit()


def parse_http_byte_range(rng: str, object_bytes: int):
    if rng == "":
        if object_bytes <= 0:
            return ("invalid", 0, 0)
        return ("full", 0, object_bytes - 1)
    if not rng.startswith("bytes="):
        return ("invalid", 0, 0)
    bounds = rng[6:]
    if bounds.count("-") != 1:
        return ("invalid", 0, 0)
    a, b = bounds.split("-", 1)
    if a == "":
        if not is_ascii_digits(b) or object_bytes <= 0:
            return ("invalid", 0, 0)
        suffix_len = int(b)
        if suffix_len <= 0:
            return ("invalid", 0, 0)
        return ("suffix", max(0, object_bytes - suffix_len), object_bytes - 1)
    if not is_ascii_digits(a) or object_bytes <= 0:
        return ("invalid", 0, 0)
    lo = int(a)
    if lo >= object_bytes:
        return ("invalid", 0, 0)
    if b == "":
        return ("explicit", lo, object_bytes - 1)
    if not is_ascii_digits(b):
        return ("invalid", 0, 0)
    raw_hi = int(b)
    if raw_hi < lo or raw_hi >= object_bytes:
        return ("invalid", 0, 0)
    return ("explicit", lo, raw_hi)


def create_private_text_exclusive(path: Path, content: str):
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(content)
        out.flush()
        os.fsync(out.fileno())


def append_private_line(path: Path, line: str):
    fd = os.open(str(path), os.O_WRONLY | os.O_APPEND)
    with os.fdopen(fd, "a", encoding="utf-8") as out:
        out.write(line + "\n")
        out.flush()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def flush_zero_body(self):
        self.wfile.flush()
        self._bytes_exact = True

    def write_payload(self, chunk):
        view = memoryview(chunk)
        total = len(view)
        # Write in bounded slices so _sent_bytes tracks confirmed lower-bound progress; socketserver
        # uses sendall, so _bytes_exact becomes True only after all slices and flush() succeed.
        while self._sent_bytes < total:
            step_end = min(total, self._sent_bytes + WRITE_SLICE_BYTES)
            written = self.wfile.write(view[self._sent_bytes : step_end])
            if written is None:
                self._sent_bytes = step_end
                continue
            if written <= 0:
                self._bytes_exact = False
                return
            self._sent_bytes += written
        self.wfile.flush()
        self._bytes_exact = True

    def handle_sync_barrier(self, query_params):
        min_id_vals = query_params.get("min_id", ["0"])
        min_warm_vals = query_params.get("min_warmups", ["0"])
        if (
            len(min_id_vals) != 1
            or len(min_warm_vals) != 1
            or not is_ascii_digits(min_id_vals[0])
            or not is_ascii_digits(min_warm_vals[0])
        ):
            self._sent_bytes = 0
            self._bytes_exact = False
            try:
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                self.flush_zero_body()
            except (BrokenPipeError, ConnectionResetError, OSError):
                self._bytes_exact = False
            return

        min_id = int(min_id_vals[0])
        min_warmups = int(min_warm_vals[0])
        with self.server.idle_cv:
            settled = self.server.idle_cv.wait_for(
                lambda: (
                    self.server.inflight_requests == 0
                    and self.server.next_id >= min_id
                    and self.server.completed_warmups >= min_warmups
                ),
                timeout=5.0,
            )
            last_id = self.server.next_id
            inflight = self.server.inflight_requests
            completed_warmups = self.server.completed_warmups
            ok_sync = bool(
                settled
                and inflight == 0
                and last_id >= min_id
                and completed_warmups >= min_warmups
            )
            events_bytes = (
                self.server.events.stat().st_size
                if ok_sync and self.server.events.exists()
                else 0
            )
        payload = json.dumps(
            {
                "synced": ok_sync,
                "last_id": last_id,
                "inflight": inflight,
                "events_bytes": events_bytes,
                "completed_warmups": completed_warmups,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        self._sent_bytes = 0
        self._bytes_exact = False
        try:
            self.send_response(200 if ok_sync else 504)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.write_payload(payload)
        except (BrokenPipeError, ConnectionResetError, OSError):
            self._bytes_exact = False

    def serve_object(self, body):
        parsed = urlsplit(self.path)
        req_path = parsed.path
        # Never record query strings or authorization headers; inspect control/LIST params in RAM.
        query_params = parse_qs(parsed.query, keep_blank_values=True)
        if body and req_path == "/__peer_sync__":
            self.handle_sync_barrier(query_params)
            return

        # Account for this handler BEFORE manifest or payload I/O so /__peer_sync__ never misses an
        # arriving request that has not yet read state.json.
        with self.server.lock:
            self.server.next_id += 1
            req_id = self.server.next_id
            self.server.inflight_requests += 1

        rng = self.headers.get("Range", "")
        match = self.headers.get("If-Match")
        if_match_text = match or ""

        start_written = False
        generation = 0
        kind = "error"
        object_tag_recorded = ""
        status = 500
        expected_bytes = 0
        content_length = 0
        object_bytes = 0
        response_tag = ""
        content_range = ""
        elected_tag_mutation = False
        disconnected = False
        error_kind = ""
        self._sent_bytes = 0
        self._bytes_exact = False

        try:
            manifest_error = ""
            state = {
                "generation": 0,
                "file": "",
                "tag": "",
                "body_status": 206,
                "body_tag_mode": "inherit",
                "body_tag": "",
                "body_tag_once": True,
                "retry_once": False,
                "paths": [],
            }
            try:
                state = json.loads(self.server.manifest.read_bytes())
            except Exception as exc:
                manifest_error = type(exc).__name__
                error_kind = manifest_error

            generation = int(state.get("generation", 0))
            tag = state.get("tag", "")
            is_warmup = (
                not manifest_error
                and body
                and req_path.rstrip("/") in allowed_buckets(state.get("paths", []))
                and query_params.get("list-type") == ["2"]
                and query_params.get("max-keys") == ["0"]
            )
            in_paths = (not manifest_error) and (req_path in state.get("paths", []))
            object_tag_recorded = tag if in_paths else ""
            changed = match not in (None, "*", tag)

            data = b""
            range_kind = "full"
            lo = 0
            hi = 0
            if in_paths:
                data = Path(state["file"]).read_bytes()
                object_bytes = len(data)
                range_kind, lo, hi = parse_http_byte_range(rng, object_bytes)

            is_probe = in_paths and (
                (not body and range_kind == "full") or range_kind == "suffix"
            )
            is_conditional_data = (
                in_paths and body and bool(match) and range_kind == "explicit"
            )

            if manifest_error:
                kind = "error"
            elif is_warmup:
                kind = "warmup"
            elif not in_paths:
                kind = "unexpected"
            elif range_kind == "invalid":
                kind = "invalid_range"
            elif is_probe:
                kind = "probe"
            elif is_conditional_data:
                kind = "data"
            else:
                kind = "get"

            elected_retry_503 = False
            tag_mode = state.get("body_tag_mode", "inherit")
            body_status_cfg = int(state.get("body_status", 206))

            with self.server.lock:
                if kind == "warmup":
                    self.server.active_probe = None
                elif kind == "probe" and not changed:
                    self.server.active_probe = {
                        "id": req_id,
                        "gen": generation,
                        "path": req_path,
                        "object_bytes": object_bytes,
                        "tag": tag,
                        "probe_first": lo if rng else object_bytes,
                    }

                ap = self.server.active_probe
                probe_bound_ok = (
                    ap is not None
                    and ap["gen"] + 1 == generation
                    and ap["path"] == req_path
                    and ap["object_bytes"] == object_bytes
                    and ap["tag"] == tag
                    and lo < ap["probe_first"]
                )

                if (
                    kind == "data"
                    and not changed
                    and bool(state.get("retry_once", False))
                ):
                    slot = self.server.retry_by_gen.get(generation)
                    if slot is None and probe_bound_ok:
                        self.server.retry_by_gen[generation] = {
                            "id": req_id,
                            "path": req_path,
                            "range": rng,
                            "if_match": if_match_text,
                            "retried": False,
                        }
                        elected_retry_503 = True
                    elif (
                        slot is not None
                        and slot["path"] == req_path
                        and slot["range"] == rng
                        and slot["if_match"] == if_match_text
                        and not slot["retried"]
                    ):
                        slot["retried"] = True
                if (
                    kind == "data"
                    and not changed
                    and not elected_retry_503
                    and body_status_cfg == 206
                    and tag_mode in ("omit", "replace")
                ):
                    if bool(state.get("body_tag_once", True)):
                        if (
                            generation not in self.server.tag_mutant_by_gen
                            and probe_bound_ok
                        ):
                            self.server.tag_mutant_by_gen[generation] = {
                                "id": req_id,
                                "range": rng,
                            }
                            elected_tag_mutation = True
                    else:
                        elected_tag_mutation = True

                start_record = {
                    "id": req_id,
                    "phase": "start",
                    "generation": generation,
                    "method": self.command,
                    "kind": kind,
                    "path": req_path,
                    "range": rng,
                    "if_match": if_match_text,
                    "object_tag": object_tag_recorded,
                }
                append_private_line(
                    self.server.events, json.dumps(start_record, separators=(",", ":"))
                )
                start_written = True

            if manifest_error:
                status = 500
                self.send_response(500)
                self.send_header("Content-Length", "0")
                self.end_headers()
                self.flush_zero_body()
                return

            if is_warmup:
                status = 200
                expected_bytes = len(WARMUP_XML)
                content_length = len(WARMUP_XML)
                self.send_response(200)
                self.send_header("Content-Type", "application/xml")
                self.send_header("Content-Length", str(content_length))
                self.end_headers()
                self.write_payload(WARMUP_XML)
                return

            if not in_paths:
                status = 404
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                self.flush_zero_body()
                return

            # Validate Range syntax and bounds BEFORE any 412 or 503 election/refusal.
            if range_kind == "invalid":
                status = 416
                self.send_response(416)
                self.send_header("Content-Length", "0")
                self.end_headers()
                self.flush_zero_body()
                return

            if is_conditional_data:
                if changed:
                    status = 412
                elif elected_retry_503:
                    status = 503
                else:
                    status = body_status_cfg
                if status != 206:
                    self.send_response(status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    self.flush_zero_body()
                    return

            if changed:
                status = 412
                self.send_response(412)
                self.send_header("Content-Length", "0")
                self.end_headers()
                self.flush_zero_body()
                return

            status = 206 if rng else 200
            content_length = hi - lo + 1
            expected_bytes = content_length if body else 0
            if elected_tag_mutation and tag_mode == "omit":
                response_tag = ""
            elif elected_tag_mutation and tag_mode == "replace":
                response_tag = state.get("body_tag", "")
            else:
                response_tag = tag

            self.send_response(status)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(content_length))
            if response_tag:
                self.send_header("ETag", response_tag)
            if rng:
                content_range = f"bytes {lo}-{hi}/{object_bytes}"
                self.send_header("Content-Range", content_range)
            self.end_headers()
            if body:
                self.write_payload(data[lo : hi + 1])
            else:
                self.flush_zero_body()
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            disconnected = True
            self._bytes_exact = False
            error_kind = type(exc).__name__
        except Exception as exc:
            self._bytes_exact = False
            error_kind = type(exc).__name__
        finally:
            complete = (
                (not disconnected)
                and (not error_kind)
                and self._bytes_exact
                and (self._sent_bytes == expected_bytes)
            )
            done_record = {
                "id": req_id,
                "phase": "done",
                "generation": generation,
                "method": self.command,
                "kind": kind,
                "path": req_path,
                "range": rng,
                "if_match": if_match_text,
                "object_tag": object_tag_recorded,
                "response_tag": response_tag,
                "tag_mutated": elected_tag_mutation,
                "content_range": content_range,
                "content_length": content_length,
                "object_bytes": object_bytes,
                "status": status,
                "expected_bytes": expected_bytes,
                "sent_bytes": self._sent_bytes,
                "bytes_exact": self._bytes_exact,
                "complete": complete,
                "disconnected": disconnected,
                "error": error_kind,
            }
            with self.server.lock:
                if not start_written:
                    fallback_start = {
                        "id": req_id,
                        "phase": "start",
                        "generation": generation,
                        "method": self.command,
                        "kind": kind,
                        "path": req_path,
                        "range": rng,
                        "if_match": if_match_text,
                        "object_tag": object_tag_recorded,
                    }
                    append_private_line(
                        self.server.events,
                        json.dumps(fallback_start, separators=(",", ":")),
                    )
                append_private_line(
                    self.server.events, json.dumps(done_record, separators=(",", ":"))
                )
                if kind == "warmup":
                    self.server.completed_warmups += 1
                elif (
                    kind == "probe"
                    and not complete
                    and self.server.active_probe is not None
                    and self.server.active_probe["id"] == req_id
                ):
                    self.server.active_probe = None
                self.server.inflight_requests -= 1
                if self.server.inflight_requests == 0:
                    self.server.idle_cv.notify_all()

    def do_GET(self):
        self.serve_object(True)

    def do_HEAD(self):
        self.serve_object(False)


if __name__ == "__main__":
    manifest = Path(sys.argv[1])
    archive_prefix = Path(sys.argv[2])
    with PeerServer(("127.0.0.1", 0), Handler) as service:
        service.manifest = manifest
        service.events = Path(str(archive_prefix) + ".events.jsonl")
        service.meta = Path(str(archive_prefix) + ".meta.json")
        service.lock = threading.Lock()
        service.idle_cv = threading.Condition(service.lock)
        service.next_id = 0
        service.inflight_requests = 0
        service.completed_warmups = 0
        service.active_probe = None
        service.retry_by_gen = {}
        service.tag_mutant_by_gen = {}
        soft_nofile, hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
        somaxconn_proc = 0
        try:
            somaxconn_proc = int(
                Path("/proc/sys/net/core/somaxconn").read_text(encoding="utf-8").strip()
            )
        except OSError:
            somaxconn_proc = int(getattr(socket, "SOMAXCONN", 0))
        create_private_text_exclusive(
            service.meta,
            json.dumps(
                {
                    "pid": os.getpid(),
                    "python_version": sys.version.split()[0],
                    "backlog_requested": PeerServer.request_queue_size,
                    "somaxconn_constant": int(getattr(socket, "SOMAXCONN", 0)),
                    "somaxconn_effective": somaxconn_proc,
                    "nofile_soft": int(soft_nofile),
                    "nofile_hard": int(hard_nofile),
                },
                separators=(",", ":"),
            )
            + "\n",
        )
        create_private_text_exclusive(service.events, "")
        print(service.server_port, flush=True)
        service.serve_forever()
