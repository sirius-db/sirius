#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0.
"""Exercise the real loader with CUDA-free backend and driver fixtures."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import unittest


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--duckdb", type=Path, required=True)
parser.add_argument("--build-dir", type=Path, required=True)
args, remaining = parser.parse_known_args()
args.duckdb = args.duckdb.resolve()
args.build_dir = args.build_dir.resolve()


def httpfs_loaded():
    result = subprocess.run(
        [
            str(args.duckdb),
            "-csv",
            "-noheader",
            "-c",
            "SELECT count(*) FROM duckdb_extensions() WHERE extension_name = 'httpfs' AND loaded",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result.stdout.strip() == "1"


# With httpfs loaded, DuckDB installs from an http:// repository over https.
HTTPS_INSTALLS = httpfs_loaded()


class Repository(ThreadingHTTPServer):
    """Serves an extension repository over HTTP with a settable ETag.

    With a certificate (a PEM file holding the certificate and its key), it serves TLS.
    """

    def __init__(self, root, certificate=None):
        self.root = root
        self.etag = '"1"'
        # ETags of files other than the current builds, by path relative to the root.
        self.etags = {}

        class Handler(BaseHTTPRequestHandler):
            def do_HEAD(handler):
                handler.respond(send_body=False)

            def do_GET(handler):
                handler.respond(send_body=True)

            def respond(handler, send_body):
                path = self.root / handler.path.lstrip("/")
                # Remote installs ask for the .gz name; DuckDB also accepts an uncompressed body.
                if path.suffix == ".gz":
                    path = path.with_suffix("")
                if not path.is_file():
                    handler.send_error(404)
                    return
                etag = self.etags.get(str(path.relative_to(self.root)), self.etag)
                if handler.headers.get("If-None-Match") == etag:
                    handler.send_response(304)
                    handler.send_header("ETag", etag)
                    handler.end_headers()
                    return
                body = path.read_bytes()
                handler.send_response(200)
                handler.send_header("ETag", etag)
                handler.send_header("Content-Length", str(len(body)))
                handler.end_headers()
                if send_body:
                    handler.wfile.write(body)

            def log_message(handler, *_):
                pass

        super().__init__(("127.0.0.1", 0), Handler)
        if certificate:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(certificate)
            self.socket = context.wrap_socket(self.socket, server_side=True)
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()

    def handle_error(self, request, client_address):
        # The update check hangs up once it has the response headers.
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"

    def stop(self):
        self.shutdown()
        self.server_close()


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="sirius-loader-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.loader = args.build_dir / "extension/sirius/sirius.duckdb_extension"
        self.fixtures = args.build_dir / "extension/sirius/test"
        self.certificate = self.root / "repository.pem"

    def serve(self, repository):
        """Serves a repository at an http:// URL, over the protocol DuckDB installs from it with."""
        if HTTPS_INSTALLS:
            key = self.root / "repository.key"
            command = (
                "openssl req -x509 -newkey rsa:2048 -nodes -days 2 -subj /CN=127.0.0.1"
                " -addext subjectAltName=IP:127.0.0.1"
            )
            subprocess.run(
                command.split() + ["-keyout", str(key), "-out", str(self.certificate)],
                check=True,
                capture_output=True,
            )
            with open(self.certificate, "a") as pem:
                pem.write(key.read_text())
        server = Repository(repository, self.certificate if HTTPS_INSTALLS else None)
        self.addCleanup(server.stop)
        return server

    def backend(self, version):
        name = f"sirius_cuda{version}"
        return self.fixtures / f"{name}.duckdb_extension"

    def query(self, sql, version=13000, driver="driver", env=None, autoinstall=False):
        environment = os.environ.copy()
        environment["LD_LIBRARY_PATH"] = (
            str(self.fixtures / driver)
            + os.pathsep
            + environment.get("LD_LIBRARY_PATH", "")
        )
        environment["SIRIUS_TEST_DRIVER_VERSION"] = str(version)
        environment.pop("SIRIUS_TEST_DRIVER_ERROR", None)
        environment.pop("SIRIUS_TEST_BACKEND_FAILURE", None)
        environment.pop("SIRIUS_DISABLE", None)
        environment.update(env or {})
        prelude = (
            f"SET extension_directories=[{quote(self.root / 'installed')}];"
            f"SET autoinstall_known_extensions={'true' if autoinstall else 'false'};"
        )
        if self.certificate.exists():
            prelude += f"SET GLOBAL ca_cert_file={quote(self.certificate)};"
        return subprocess.run(
            [str(args.duckdb), "-unsigned", "-json", "-c", prelude + sql],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def assert_failure(self, result, message):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(message, result.stderr)
        self.assertNotIn('"exception_type"', result.stderr)

    def rows(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def status(self, sql, **kwargs):
        return self.rows(self.query(sql + "SELECT * FROM sirius_status();", **kwargs))[
            0
        ]

    def assert_fallback(self, sql, reason, **kwargs):
        """LOAD succeeds, queries run on the CPU, and explicit GPU requests fail with the reason."""
        status = self.status(sql, **kwargs)
        self.assertFalse(status["backend_loaded"])
        self.assertFalse(status["gpu_execution"])
        self.assertIn(reason, status["fallback_reason"])
        self.assertEqual(
            self.rows(
                self.query(
                    sql
                    + "SET gpu_execution = false;"
                    + "SELECT sum(i)::BIGINT AS total, current_setting('gpu_execution') AS enabled"
                    + " FROM range(1000) t(i);",
                    **kwargs,
                )
            ),
            [{"total": 499500, "enabled": False}],
        )
        for request in [
            "SET gpu_execution = true;",
            "SET GLOBAL gpu_execution = true;",
            "SELECT * FROM gpu_execution('SELECT 42');",
        ]:
            with self.subTest(request=request):
                self.assert_failure(self.query(sql + request, **kwargs), reason)
        return status

    def test_driver_boundaries_and_repeated_load(self):
        for version, backend in [
            (12080, 12),
            (12090, 12),
            (12999, 12),
            (13000, 13),
            (13020, 13),
            (14000, 13),
        ]:
            with self.subTest(version=version):
                result = self.query(
                    f"INSTALL {quote(self.backend(backend))};"
                    f"INSTALL {quote(self.loader)};"
                    "LOAD sirius; LOAD sirius;"
                    "SELECT sirius_test_backend() AS test_backend, s.*"
                    " FROM sirius_status() s;",
                    version=version,
                )
                self.assertEqual(
                    self.rows(result),
                    [
                        {
                            "test_backend": backend,
                            "driver_found": True,
                            "cuda_driver_version": f"{version // 1000}.{version % 1000 // 10}",
                            "backend": f"sirius_cuda{backend}",
                            "backend_loaded": True,
                            "gpu_execution": True,
                            "fallback_reason": None,
                        }
                    ],
                )

    def test_status_reports_disabled_gpu_execution(self):
        status = self.status(
            f"INSTALL {quote(self.backend(13))}; LOAD {quote(self.loader)};"
            "SET gpu_execution = false;"
        )
        self.assertTrue(status["backend_loaded"])
        self.assertFalse(status["gpu_execution"])

    def test_status_reports_disabled_runtime(self):
        status = self.status(
            f"INSTALL {quote(self.backend(13))}; LOAD {quote(self.loader)};",
            env={"SIRIUS_DISABLE": "1"},
        )
        self.assertTrue(status["backend_loaded"])
        self.assertFalse(status["gpu_execution"])
        self.assertIsNone(status["fallback_reason"])

    def test_prepared_status_reads_current_setting(self):
        result = self.query(
            f"INSTALL {quote(self.backend(13))}; LOAD {quote(self.loader)};"
            "SET gpu_execution = false;"
            "PREPARE status AS SELECT gpu_execution FROM sirius_status();"
            "SET gpu_execution = true;"
            "EXECUTE status;"
        )
        self.assertEqual(self.rows(result), [{"gpu_execution": True}])

    def test_loaded_backend_owns_gpu_execution(self):
        result = self.query(
            f"INSTALL {quote(self.backend(13))}; LOAD {quote(self.loader)};"
            "SELECT count(*) AS stubs FROM duckdb_functions()"
            " WHERE function_name = 'gpu_execution';"
        )
        self.assertEqual(self.rows(result), [{"stubs": 0}])

    def test_loaded_backend_owns_sirius_licenses(self):
        result = self.query(
            f"INSTALL {quote(self.backend(13))}; LOAD {quote(self.loader)};"
            "SELECT extension_name FROM duckdb_functions()"
            " WHERE function_name = 'sirius_licenses';"
        )
        self.assertEqual(self.rows(result), [{"extension_name": "sirius_cuda13"}])

    def test_backend_loaded_after_fallback_owns_sirius_licenses(self):
        result = self.query(
            f"LOAD {quote(self.loader)}; LOAD {quote(self.backend(13))};"
            "SELECT extension_name FROM duckdb_functions()"
            " WHERE function_name = 'sirius_licenses';",
            version=12000,
        )
        self.assertEqual(self.rows(result), [{"extension_name": "sirius_cuda13"}])

    def test_extension_description_with_backend(self):
        result = self.query(
            f"INSTALL {quote(self.backend(13))}; LOAD {quote(self.loader)};"
            "SELECT description LIKE 'Runs supported SQL queries on NVIDIA GPUs%' AS described"
            " FROM duckdb_extensions() WHERE extension_name = 'sirius';"
        )
        self.assertEqual(self.rows(result), [{"described": True}])

    def test_unsupported_driver(self):
        for version in [0, 11080, 11999, 12000, 12070]:
            with self.subTest(version=version):
                status = self.assert_fallback(
                    f"LOAD {quote(self.loader)};",
                    "Sirius requires an NVIDIA driver supporting CUDA 12.8 or newer: "
                    f"reported CUDA version {version // 1000}.{version % 1000 // 10}",
                    version=version,
                )
                self.assertTrue(status["driver_found"])
                self.assertEqual(
                    status["cuda_driver_version"],
                    f"{version // 1000}.{version % 1000 // 10}",
                )
                self.assertIsNone(status["backend"])

    def test_driver_query_error(self):
        status = self.assert_fallback(
            f"LOAD {quote(self.loader)};",
            "cuDriverGetVersion failed with error 999",
            env={"SIRIUS_TEST_DRIVER_ERROR": "999"},
        )
        self.assertTrue(status["driver_found"])
        self.assertIsNone(status["cuda_driver_version"])

    def test_missing_version_symbol(self):
        self.assert_fallback(
            f"LOAD {quote(self.loader)};",
            "has no cuDriverGetVersion",
            driver="missing-symbol",
        )

    def test_missing_driver(self):
        status = self.assert_fallback(
            f"LOAD {quote(self.loader)};",
            "Sirius requires an NVIDIA driver supporting CUDA 12.8 or newer: "
            "cannot open libcuda.so.1",
            env={"LD_PRELOAD": str(self.fixtures / "libsirius_test_hide_driver.so")},
        )
        self.assertEqual(
            {k: status[k] for k in ["driver_found", "cuda_driver_version", "backend"]},
            {"driver_found": False, "cuda_driver_version": None, "backend": None},
        )

    def test_fallback_is_silent_and_logged(self):
        hide = {"LD_PRELOAD": str(self.fixtures / "libsirius_test_hide_driver.so")}
        result = self.query(f"LOAD {quote(self.loader)};", env=hide)
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))
        result = self.query(
            "CALL enable_logging(level = 'info', storage = 'memory');"
            f"LOAD {quote(self.loader)};"
            "SELECT message FROM duckdb_logs WHERE message LIKE '%Sirius%';",
            env=hide,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        # The CLI first prints an empty result for CALL enable_logging.
        [entry] = json.loads(result.stdout.splitlines()[-1])
        self.assertRegex(
            entry["message"],
            r"^Sirius GPU execution is unavailable; queries run on DuckDB's CPU engine\. "
            r"Sirius requires an NVIDIA driver supporting CUDA 12.8 or newer: cannot open",
        )

    def test_does_not_fall_back_to_cuda12(self):
        status = self.assert_fallback(
            f"INSTALL {quote(self.backend(12))}; LOAD {quote(self.loader)};",
            "Sirius selected sirius_cuda13 for CUDA driver version 13.0",
        )
        self.assertEqual(status["backend"], "sirius_cuda13")
        self.assertIn("not found", status["fallback_reason"])
        self.assertNotIn("automatically install", status["fallback_reason"])
        self.assert_failure(
            self.query(
                f"INSTALL {quote(self.backend(12))}; LOAD {quote(self.loader)};"
                "SELECT sirius_test_backend();"
            ),
            "sirius_test_backend does not exist",
        )

    def test_unavailable_repository(self):
        load = (
            f"SET autoinstall_extension_repository={quote(self.root / 'missing')};"
            f"LOAD {quote(self.loader)};"
        )
        status = self.assert_fallback(
            load,
            "Sirius selected sirius_cuda13 for CUDA driver version 13.0",
            autoinstall=True,
        )
        self.assertEqual(status["backend"], "sirius_cuda13")
        result = self.query(load, autoinstall=True)
        self.assertEqual((result.returncode, result.stdout), (0, ""))
        self.assertRegex(
            result.stderr,
            r"^Sirius: installing sirius_cuda13\. .*\n"
            r"Sirius: installing sirius_cuda13 failed after \d+\.\d s\.\n"
            r"Sirius: queries run on DuckDB's CPU engine; .*sirius_status\(\).*\n$",
        )

    def test_selected_backend_already_loaded(self):
        result = self.query(
            f"LOAD {quote(self.backend(13))}; LOAD {quote(self.loader)};"
            "SELECT sirius_test_backend() AS backend, backend_loaded FROM sirius_status();"
        )
        self.assertEqual(self.rows(result), [{"backend": 13, "backend_loaded": True}])

    def test_backend_initialization_error(self):
        # Once the backend starts initializing, a failure is reported rather than hidden.
        for autoinstall in [False, True]:
            with self.subTest(autoinstall=autoinstall):
                result = self.query(
                    f"INSTALL {quote(self.backend(13))}; LOAD {quote(self.loader)};",
                    env={"SIRIUS_TEST_BACKEND_FAILURE": "1"},
                    autoinstall=autoinstall,
                )
                self.assert_failure(result, "Backend initialization failed for test")
                self.assertIn("Sirius selected sirius_cuda13", result.stderr)
                self.assertNotIn("run INSTALL", result.stderr)
                self.assertNotIn("automatically install", result.stderr)

    def test_backends_reject_aliases_before_registration(self):
        for backend, other in [(12, 13), (13, 12)]:
            for alias in ["previous_backend", f"sirius_cuda{other}"]:
                with self.subTest(backend=backend, alias=alias):
                    result = self.query(
                        f"LOAD {quote(self.backend(backend))} AS {alias};",
                        env={"SIRIUS_TEST_BACKEND_FAILURE": "1"},
                    )
                    self.assert_failure(
                        result, f"Cannot load sirius_cuda{backend} under an alias"
                    )
                    self.assertNotIn(
                        "Backend initialization failed for test", result.stderr
                    )

    def test_loader_rejects_backend_names(self):
        for backend in [12, 13]:
            with self.subTest(backend=backend):
                self.assert_failure(
                    self.query(
                        f"LOAD {quote(self.loader)} AS sirius_cuda{backend};",
                        version=backend * 1000,
                    ),
                    "Cannot load sirius under a CUDA backend name",
                )

    def test_conflicting_loaded_backend(self):
        self.assert_failure(
            self.query(f"LOAD {quote(self.backend(12))}; LOAD {quote(self.loader)};"),
            "Cannot load sirius_cuda13 while sirius_cuda12 is already loaded",
        )

    def repository_with_backend(self, version):
        """Lays out a local extension repository holding the given test backend."""
        result = self.query(
            "SELECT library_version, source_id, platform FROM pragma_version(), pragma_platform();"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        host = json.loads(result.stdout)[0]
        version_dir = (
            host["source_id"]
            if "dev" in host["library_version"]
            else host["library_version"]
        )
        repository = self.root / "repository"
        destination = (
            repository / version_dir / host["platform"] / self.backend(version).name
        )
        destination.parent.mkdir(parents=True)
        shutil.copyfile(self.backend(version), destination)
        self.revision, self.platform = version_dir, host["platform"]
        return repository

    def test_auto_install_from_repository(self):
        repository = self.repository_with_backend(13)
        result = self.query(
            f"SET autoinstall_extension_repository={quote(repository)};"
            f"LOAD {quote(self.loader)}; SELECT sirius_test_backend() AS backend;",
            autoinstall=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [{"backend": 13}])
        self.assertRegex(
            result.stderr,
            r"^Sirius: installing sirius_cuda13\. .*\n"
            r"Sirius: installed sirius_cuda13 in \d+\.\d s\.\n$",
        )
        self.assertTrue(
            list((self.root / "installed").rglob("sirius_cuda13.duckdb_extension"))
        )
        # Installed backends load without a message.
        result = self.query(
            f"SET autoinstall_extension_repository={quote(repository)};"
            f"LOAD {quote(self.loader)}; SELECT sirius_test_backend() AS backend;",
            autoinstall=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")

    def test_release_extracts_embedded_notices(self):
        script = (
            Path(__file__).resolve().parents[3]
            / "scripts/extract_third_party_notices.py"
        )
        result = subprocess.run(
            [
                "python3",
                str(script),
                str(self.loader),
                "--require",
                "DuckDB",
                "--require",
                "fast_float (vendored by DuckDB)",
            ],
            check=True,
            capture_output=True,
        )
        expected = (
            args.build_dir / "extension/sirius/THIRD_PARTY_NOTICES.txt"
        ).read_bytes()
        self.assertEqual(result.stdout, expected)
        result = subprocess.run(
            ["python3", str(script), str(self.loader), "--require", "fast_float"],
            capture_output=True,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"notices do not list fast_float", result.stderr)

        sections = subprocess.check_output(
            ["readelf", "-SW", str(self.loader)], text=True
        )
        notice_section = re.search(
            r"^\s*\[\s*(\d+)\]\s+\.sirius_notices\s", sections, re.MULTILINE
        )
        self.assertIsNotNone(notice_section)
        invalid = self.root / "oversized_notices.duckdb_extension"
        shutil.copyfile(self.loader, invalid)
        with invalid.open("r+b") as extension:
            header = extension.read(64)
            (table_offset,) = struct.unpack_from("<Q", header, 0x28)
            (entry_size,) = struct.unpack_from("<H", header, 0x3A)
            # Set the section's sh_size beyond the available data.
            extension.seek(table_offset + entry_size * int(notice_section[1]) + 0x20)
            extension.write(struct.pack("<Q", invalid.stat().st_size))
        result = subprocess.run(
            ["python3", str(script), str(invalid)], capture_output=True
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, b"")
        self.assertIn(
            b".sirius_notices section extends beyond end of file", result.stderr
        )

        rows = self.rows(
            self.query(
                f"LOAD {quote(self.loader)};"
                "SELECT component, license_text FROM sirius_licenses();",
                version=12000,
            )
        )
        self.assertGreater(len(rows), 20)
        for row in rows:
            self.assertIn(row["license_text"].encode(), expected, row["component"])

    def test_reports_backend_update(self):
        server = self.serve(self.repository_with_backend(13))
        load = (
            f"SET autoinstall_extension_repository={quote(server.url)};"
            f"LOAD {quote(self.loader)}; SELECT sirius_test_backend() AS backend;"
        )
        notice = (
            "Sirius: an update for sirius_cuda13 is available. "
            "Run UPDATE EXTENSIONS (sirius_cuda13); and restart DuckDB to use it.\n"
        )

        result = self.query(load, autoinstall=True)
        self.assertEqual(self.rows(result), [{"backend": 13}])
        self.assertIn("Sirius: installed sirius_cuda13", result.stderr)

        # The installed build is current.
        result = self.query(load, autoinstall=True)
        self.assertEqual(self.rows(result), [{"backend": 13}])
        self.assertEqual(result.stderr, "")

        # A new build is published: LOAD reports it but keeps the installed one.
        server.etag = '"2"'
        result = self.query(load, autoinstall=True)
        self.assertEqual(self.rows(result), [{"backend": 13}])
        self.assertEqual(result.stderr, notice)

        # The check is skipped without autoinstall.
        result = self.query(load)
        self.assertEqual(self.rows(result), [{"backend": 13}])
        self.assertEqual(result.stderr, "")

        # An unreachable repository does not affect LOAD.
        server.stop()
        result = self.query(load, autoinstall=True)
        self.assertEqual(self.rows(result), [{"backend": 13}])
        self.assertEqual(result.stderr, "")

    def test_reports_update_for_pinned_version(self):
        repository = self.repository_with_backend(13)
        name = self.backend(13).name
        pinned = Path("sirius_cuda13/v0") / self.revision / self.platform / name
        (repository / pinned).parent.mkdir(parents=True)
        shutil.copyfile(self.backend(13), repository / pinned)
        server = self.serve(repository)
        server.etags[str(pinned)] = '"v0"'
        result = self.query(
            f"FORCE INSTALL sirius_cuda13 FROM {quote(server.url)} VERSION 'v0';"
            f"SET autoinstall_extension_repository={quote(server.url)};"
            f"LOAD {quote(self.loader)}; SELECT sirius_test_backend() AS backend;",
            autoinstall=True,
        )
        # The current build differs from the pinned one, as UPDATE EXTENSIONS would find.
        self.assertEqual(self.rows(result), [{"backend": 13}])
        self.assertIn(
            "Sirius: an update for sirius_cuda13 is available.", result.stderr
        )

    def test_loader_has_no_cuda_or_engine_dependency(self):
        result = subprocess.run(
            ["readelf", "-d", str(self.loader)],
            check=True,
            capture_output=True,
            text=True,
        )
        for line in result.stdout.splitlines():
            if "(NEEDED)" in line:
                self.assertNotRegex(line, r"lib(cuda|cudart|cudf|cuvs|rmm|sirius)")


unittest.main(argv=[__file__, *remaining])
