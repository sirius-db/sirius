"""Check flushed gateway events across successful and failed statements."""

import json
import os
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path

GATEWAY = Path(__file__).resolve().parents[2] / "gateway/build/release/duckdb"


def events(root, entity):
    for path in root.glob(f"*/{entity}/*.ndjson"):
        for line in path.read_text().splitlines():
            yield json.loads(line)


@unittest.skipUnless(GATEWAY.exists(), "requires a gateway build")
class GatewayTelemetry(unittest.TestCase):
    def test_replay_queries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]

            # The changed CSV schema makes only the last entry fail on the second replay.
            result = subprocess.run(
                [GATEWAY, "-no-agent", "-batch"],
                input=f"""
                SET GLOBAL sirius_gateway_duckdb_binary = '{GATEWAY}';
                SET GLOBAL sirius_gateway_query_id_setting = 'VARIABLE sirius_query_id';
                SET GLOBAL sirius_gateway_log_dir = '{root}/logs';
                FROM sirius_gateway_start(1, quack_base_port := {port});
                COPY (SELECT 1 AS x) TO '{root}/data.csv';
                FROM sirius_gateway_run('SET s3_secret_access_key = ''hidden''');
                FROM sirius_gateway_run('CREATE VIEW v AS SELECT x FROM read_csv(''{root}/data.csv'')');
                FROM sirius_gateway_restart();
                COPY (SELECT 1 AS y) TO '{root}/data.csv';
                FROM sirius_gateway_restart();
                FROM sirius_gateway_stop();
                """,
                env=dict(
                    os.environ,
                    SIRIUS_GATEWAY_TELEMETRY_ENABLE_QUENT="true",
                    SIRIUS_GATEWAY_TELEMETRY_EXPORTER="ndjson",
                    SIRIUS_GATEWAY_TELEMETRY_TARGET=directory,
                ),
                text=True,
                capture_output=True,
                timeout=30,
            )
            self.assertIn("replaying", result.stderr)
            (engine,) = events(root, "Engine")
            groups = list(events(root, "QueryGroup"))
            self.assertEqual(len(groups), 2)
            (replay,) = [
                g for g in groups if g["data"]["Declaration"]["label"] == "ddl-replay"
            ]
            self.assertEqual(
                replay["data"]["Declaration"]["engine_id"]["target"], engine["id"]
            )
            queries = {}
            for event in events(root, "Query"):
                queries.setdefault(event["id"], []).append(event["data"])
            self.assertEqual(len(queries), 6)
            self.assertNotIn("hidden", str(queries))
            results = []
            for history in queries.values():
                if history[0]["Init"]["query_group_id"]["target"] == replay["id"]:
                    self.assertIn("Running", history[1])
                    results.append(history[2]["Finished"]["success"])
            self.assertEqual(results, [True, True, True, False])

    def test_query_lifecycle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = dict(
                os.environ,
                SIRIUS_GATEWAY_TELEMETRY_ENABLE_QUENT="true",
                SIRIUS_GATEWAY_TELEMETRY_EXPORTER="ndjson",
                SIRIUS_GATEWAY_TELEMETRY_TARGET=directory,
            )
            # Catalog reads run locally. The SET fails before admission without workers.
            result = subprocess.run(
                [GATEWAY, "-no-agent", "-batch"],
                input="""
                SET GLOBAL sirius_gateway_join_wait = 0;
                FROM sirius_gateway_run('SELECT 1 FROM duckdb_settings() LIMIT 1');
                FROM sirius_gateway_run('SELECT missing_column FROM duckdb_settings()');
                FROM sirius_gateway_run('SET s3_secret_access_key = ''hidden''');
                """,
                text=True,
                capture_output=True,
                env=env,
                timeout=15,
            )
            self.assertIn("missing_column", result.stderr)
            self.assertIn("sirius_gateway_add_worker", result.stderr)
            (group,) = events(root, "QueryGroup")
            queries = {}
            for event in events(root, "Query"):
                queries.setdefault(event["id"], []).append(event["data"])

            outcomes = {}
            for history in queries.values():
                init = history[0]["Init"]
                self.assertEqual(init["query_group_id"]["target"], group["id"])
                outcomes[init["instance_name"]] = (
                    [next(iter(data)) for data in history],
                    history[-1]["Finished"]["success"],
                )

            executed = ["Init", "Running", "Finished"]
            self.assertEqual(len(queries), 3)
            self.assertEqual(
                outcomes,
                {
                    "SELECT 1 FROM duckdb_settings() LIMIT 1": (executed, True),
                    "SELECT missing_column FROM duckdb_settings()": (executed, False),
                    "[redacted]": (["Init", "Finished"], False),
                },
            )
