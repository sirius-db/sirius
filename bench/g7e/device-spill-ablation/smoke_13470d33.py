# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Run the untimed, separate-process S3 and GPU preflight for one matrix case."""

import os
from pathlib import Path
import sys

import yaml

import run as ab


def main(harness, source, config, output):
    _, _, _, _, identify, verify_s3, _ = ab.dependencies()
    from checks import verify_spill
    from ktls_guard import snapshot, validate

    verify_s3(source, identify()["region"])
    document = yaml.safe_load(config.read_text())
    verify_spill(document)
    logdir = output / "benchmark/smoke/log_dir"
    logdir.mkdir(parents=True)
    document["sirius"]["telemetry"] = dict(
        enable_quent=True, output_directory=str(output / "quent")
    )
    effective = output / "config.yaml"
    effective.write_text(yaml.safe_dump(document, sort_keys=False))
    os.environ.update(SIRIUS_CONFIG_FILE=str(effective), SIRIUS_LOG_DIR=str(logdir))
    sys.path.insert(0, str(harness))
    import performance_test as module

    connect = module.duckdb.connect

    def cache_off(*args, **kwargs):
        kwargs.setdefault("config", {})["enable_external_file_cache"] = "false"
        return connect(*args, **kwargs)

    module.duckdb.connect = cache_off
    before = snapshot()
    with module.open_connection(
        source, gpu_execution=True, s3_input=module.S3Input(source)
    ) as connection:
        if connection.execute(
            "SELECT current_setting('enable_external_file_cache')"
        ).fetchone() != (False,):
            raise RuntimeError("External file cache is enabled")
        if connection.execute("SELECT count(*) FROM region").fetchall() != [(5,)]:
            raise RuntimeError("Unexpected TPC-H region count")
    proof = validate(output, before, snapshot())
    logs = "\n".join(p.read_text(errors="replace") for p in logdir.glob("*.log"))
    if not (
        proof["correct"]
        and "physical plan replaced with GPU operator" in logs
        and "Transparent GPU execution: query completed" in logs
        and any((output / "quent").rglob("*.qmi"))
    ):
        raise RuntimeError("Missing kTLS, GPU or Quent evidence")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
