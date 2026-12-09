// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "generate")]

use std::{fs, path::Path, process::Command};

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
