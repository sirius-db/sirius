// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#![allow(dead_code)]

use serde_json::Value;
use starrocks_plan_translator::{AssignmentReceipt, AttemptKey, HostConfig};
use starrocks_thrift::internal_service::TExecPlanFragmentParams;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};
use thrift::protocol::{TBinaryInputProtocol, TSerializable};

pub fn directory() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let translator = if manifest.ends_with("starrocks-plan-translator") {
        manifest.to_owned()
    } else {
        manifest.join("crates/starrocks-plan-translator")
    };
    translator.join("tests/fixtures/lake")
}

pub fn cell(name: &str) -> &'static Value {
    static CELLS: OnceLock<Value> = OnceLock::new();
    &CELLS.get_or_init(|| serde_json::from_str(include_str!("assignments.json")).unwrap())[name]
}

pub fn params(name: &str, index: usize) -> TExecPlanFragmentParams {
    let hex = cell(name)["wire"][index].as_str().unwrap();
    let (pairs, tail) = hex.as_bytes().as_chunks::<2>();
    assert!(tail.is_empty(), "incomplete fixture byte");
    let bytes: Vec<_> = pairs
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect();
    TExecPlanFragmentParams::read_from_in_protocol(&mut TBinaryInputProtocol::new(
        bytes.as_slice(),
        true,
    ))
    .unwrap()
}

pub fn ticket(name: &str) -> AttemptKey {
    let v = &cell(name)["evidence"]["ticket"];
    AttemptKey {
        query_hi: v[0].as_i64().unwrap(),
        query_lo: v[1].as_i64().unwrap(),
        epoch: v[2].as_u64().unwrap(),
    }
}

pub fn host() -> HostConfig {
    HostConfig {
        authorized_prefixes: vec!["s3://fixture-bucket-1/".into()],
    }
}

pub fn receipt(name: &str) -> AssignmentReceipt {
    // Read the frozen evidence, not an inventory inferred from the plan under test.
    let path = directory().join("receipts").join(format!("{name}.json"));
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing frozen receipt {}: {e}", path.display()));
    AssignmentReceipt::from_manifest(&text).expect("invalid fixture receipt, not a feature red")
}
