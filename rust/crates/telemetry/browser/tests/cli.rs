// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "generate")]

use std::{fs, path::Path, process::Command};

use quent_io::{
    ExporterOptions,
    filesystem::{Format, exporter::Options},
};
use serde_json::Value;
use sirius_telemetry_instrumentation as instrumentation;

fn write_telemetry(path: &Path) {
    let context = instrumentation::Context::<instrumentation::Sirius>::try_new(
        ExporterOptions::FileSystem(Options::new(Format::Ndjson, path.to_path_buf())),
    )
    .unwrap();
    context
        .observer::<instrumentation::Engine>()
        .handle()
        .init(Some("Sirius".into()))
        .unwrap();
}

#[test]
fn prints_the_quent_revision_from_the_bundle() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("telemetry");
    let output = dir.path().join("trace.quent-browser");
    write_telemetry(&input);

    let result = Command::new(env!("CARGO_BIN_EXE_sirius-quent-browser-bundle"))
        .arg(input)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let bytes = fs::read(output).unwrap();
    let bundle = quent_browser_bundle::decode(&bytes).unwrap();
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert_eq!(
        stdout
            .lines()
            .find_map(|line| line.strip_prefix("quent_revision: ")),
        Some(bundle.metadata.quent_revision.as_str())
    );
}

fn assert_matches_bundle(json: &[u8], output: &Path) {
    let reported: Value = serde_json::from_slice(json).unwrap();
    let bytes = fs::read(output).unwrap();
    let bundle = quent_browser_bundle::decode(&bytes).unwrap();
    assert_eq!(reported["model_name"], bundle.metadata.model_name);
    assert_eq!(reported["schema_digest"], bundle.metadata.schema_digest);
    assert_eq!(reported["format_version"], bundle.metadata.format_version);
    assert_eq!(reported["quent_revision"], bundle.metadata.quent_revision);
    assert_eq!(reported["engine_id"], bundle.metadata.engine_id.to_string());
    assert_eq!(reported["context_count"], bundle.metadata.context_ids.len());
    let events: Vec<quent_events::Event<sirius_telemetry_store::SiriusEvent>> =
        postcard::from_bytes(bundle.payload).unwrap();
    assert_eq!(reported["event_count"], events.len());
}

#[test]
fn metadata_json_defaults_to_stdout() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("telemetry");
    let output = dir.path().join("trace.quent-browser");
    write_telemetry(&input);
    let result = Command::new(env!("CARGO_BIN_EXE_sirius-quent-browser-bundle"))
        .arg(input)
        .arg("--output")
        .arg(&output)
        .arg("--metadata-json")
        .output()
        .unwrap();

    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_matches_bundle(&result.stdout, &output);
}

#[test]
fn metadata_json_can_be_written_to_a_file() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("telemetry");
    let output = dir.path().join("trace.quent-browser");
    let metadata = dir.path().join("metadata").join("trace.json");
    write_telemetry(&input);
    let result = Command::new(env!("CARGO_BIN_EXE_sirius-quent-browser-bundle"))
        .arg(input)
        .arg("--output")
        .arg(&output)
        .arg("--metadata-json")
        .arg(&metadata)
        .output()
        .unwrap();

    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(result.stdout.is_empty());
    assert_matches_bundle(&fs::read(metadata).unwrap(), &output);
}

#[test]
fn metadata_json_cannot_replace_the_input_or_bundle() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("telemetry");
    let output = dir.path().join("trace.quent-browser");
    let nested = dir.path().join("nested");
    write_telemetry(&input);
    fs::create_dir(&nested).unwrap();

    for metadata in [input.clone(), nested.join("..").join("trace.quent-browser")] {
        let result = Command::new(env!("CARGO_BIN_EXE_sirius-quent-browser-bundle"))
            .arg(&input)
            .arg("--output")
            .arg(&output)
            .arg("--metadata-json")
            .arg(metadata)
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(
            String::from_utf8_lossy(&result.stderr)
                .contains("metadata output must differ from the input and bundle paths")
        );
        assert!(!output.exists());
    }
}

fn assert_rejects_same_path(dir: &Path, output: &Path) {
    let result = Command::new(env!("CARGO_BIN_EXE_sirius-quent-browser-bundle"))
        .current_dir(dir)
        .arg("test.zip")
        .arg("--output")
        .arg(output)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert_eq!(
        String::from_utf8_lossy(&result.stderr).trim(),
        "input and output cannot be the same"
    );
    assert_eq!(fs::read(dir.join("test.zip")).unwrap(), b"input");
}

#[test]
fn rejects_alternate_paths_to_the_input() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("test.zip");
    fs::write(&input, b"input").unwrap();
    fs::create_dir(dir.path().join("nested")).unwrap();

    for output in [
        Path::new("./test.zip"),
        Path::new("nested/../test.zip"),
        &input,
    ] {
        assert_rejects_same_path(dir.path(), output);
    }
}

#[cfg(unix)]
#[test]
fn rejects_a_symlink_to_the_input() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("test.zip"), b"input").unwrap();
    std::os::unix::fs::symlink("test.zip", dir.path().join("alias.zip")).unwrap();

    assert_rejects_same_path(dir.path(), Path::new("alias.zip"));
}
