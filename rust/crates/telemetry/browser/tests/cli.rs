// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "generate")]

use std::{fs, path::Path, process::Command};

use quent_io::{
    ExporterOptions,
    filesystem::{Format, exporter::Options},
};
use sirius_telemetry_instrumentation as instrumentation;

fn write_recording(input: &Path) {
    let context = instrumentation::Context::<instrumentation::Sirius>::try_new(
        ExporterOptions::FileSystem(Options::new(Format::Ndjson, input.to_owned())),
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
    write_recording(&input);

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

#[test]
fn replacing_an_existing_bundle_requires_force() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("telemetry");
    let output = dir.path().join("trace.quent-browser");
    write_recording(&input);
    fs::write(&output, b"existing output").unwrap();

    let mut command = Command::new(env!("CARGO_BIN_EXE_sirius-quent-browser-bundle"));
    command.arg(&input).arg("--output").arg(&output);
    let result = command.output().unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("--force"));
    assert_eq!(fs::read(&output).unwrap(), b"existing output");

    let result = command.arg("--force").output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    quent_browser_bundle::decode(&fs::read(&output).unwrap()).unwrap();
}

fn assert_rejects_same_path(dir: &Path, output: &Path) {
    let result = Command::new(env!("CARGO_BIN_EXE_sirius-quent-browser-bundle"))
        .current_dir(dir)
        .arg("test.zip")
        .arg("--output")
        .arg(output)
        .arg("--force")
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
