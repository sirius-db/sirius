// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "sirius-engine")]
#[path = "../crates/starrocks-plan-translator/tests/fixtures/lake/fixture.rs"]
mod fixture;

use prost::Message;
use starrocks_thrift::{
    data::TResultBatch,
    internal_service::{TExecBatchPlanFragmentsParams, TExecPlanFragmentParams},
    plan_nodes::{TFileScanNode, TPlanNodeType},
};
use std::{
    env, fs,
    io::{Cursor, Read, Write},
    net::{SocketAddr, TcpStream},
    path::PathBuf,
    time::Duration,
};
use thrift::protocol::{TBinaryInputProtocol, TBinaryOutputProtocol, TSerializable};

// These are the stable wire fields of the pinned BRPC/StarRocks IDLs. No L6
// controller symbols: this target must also build on L5 for its independent red.
#[derive(Clone, PartialEq, Message)]
struct Method {
    #[prost(string, required, tag = "1")]
    service: String,
    #[prost(string, required, tag = "2")]
    name: String,
}
#[derive(Clone, PartialEq, Message)]
struct TransportStatus {
    #[prost(int32, optional, tag = "1")]
    code: Option<i32>,
}
#[derive(Clone, PartialEq, Message)]
struct Meta {
    #[prost(message, optional, tag = "1")]
    method: Option<Method>,
    #[prost(message, optional, tag = "2")]
    result: Option<TransportStatus>,
    #[prost(int64, optional, tag = "4")]
    correlation: Option<i64>,
    #[prost(int32, optional, tag = "5")]
    attachment: Option<i32>,
}
#[derive(Clone, PartialEq, Message)]
struct Id {
    #[prost(int64, required, tag = "1")]
    hi: i64,
    #[prost(int64, required, tag = "2")]
    lo: i64,
}
#[derive(Clone, PartialEq, Message)]
struct Fetch {
    #[prost(message, required, tag = "1")]
    id: Id,
}
#[derive(Clone, PartialEq, Message)]
struct Status {
    #[prost(int32, required, tag = "1")]
    code: i32,
}
#[derive(Clone, PartialEq, Message)]
struct Reply {
    #[prost(message, optional, tag = "1")]
    status: Option<Status>,
}
#[derive(Clone, PartialEq, Message)]
struct FetchResult {
    #[prost(message, required, tag = "1")]
    status: Status,
    #[prost(int64, optional, tag = "2")]
    seq: Option<i64>,
    #[prost(bool, optional, tag = "3")]
    eos: Option<bool>,
}
fn binary<T: TSerializable>(x: &T) -> Vec<u8> {
    let mut v = Vec::new();
    x.write_to_out_protocol(&mut TBinaryOutputProtocol::new(&mut v, true))
        .unwrap();
    v
}
fn address(var: &str) -> SocketAddr {
    let a: SocketAddr = env::var(var)
        .unwrap_or_else(|_| panic!("missing isolated linked rig: {var}"))
        .parse()
        .unwrap();
    assert!(
        a.ip().is_loopback(),
        "use a dedicated loopback test service"
    );
    a
}
fn call(
    addr: SocketAddr,
    serial: i64,
    name: &str,
    body: &[u8],
    attachment: Vec<u8>,
) -> (Vec<u8>, Vec<u8>) {
    let guard = Duration::from_secs(10);
    let mut s = TcpStream::connect_timeout(&addr, guard).expect("linked CN not listening");
    s.set_read_timeout(Some(guard)).unwrap();
    s.set_write_timeout(Some(guard)).unwrap();
    let m = Meta {
        method: Some(Method {
            service: "PInternalService".into(),
            name: name.into(),
        }),
        result: None,
        correlation: Some(serial),
        attachment: Some(attachment.len().try_into().unwrap()),
    }
    .encode_to_vec();
    s.write_all(b"PRPC").unwrap();
    s.write_all(
        &u32::try_from(m.len() + body.len() + attachment.len())
            .unwrap()
            .to_be_bytes(),
    )
    .unwrap();
    s.write_all(&u32::try_from(m.len()).unwrap().to_be_bytes())
        .unwrap();
    for b in [&m[..], body, &attachment[..]] {
        s.write_all(b).unwrap();
    }
    let mut h = [0u8; 12];
    s.read_exact(&mut h)
        .expect("no bounded dispatch/fetch reply");
    assert_eq!(&h[..4], b"PRPC");
    let len = u32::from_be_bytes(h[4..8].try_into().unwrap()) as usize;
    let ml = u32::from_be_bytes(h[8..].try_into().unwrap()) as usize;
    assert!(ml <= len && len <= 4 << 20);
    let mut v = vec![0; len];
    s.read_exact(&mut v).unwrap();
    let m = Meta::decode(&v[..ml]).unwrap();
    assert_eq!(m.correlation, Some(serial));
    assert_eq!(m.result.unwrap().code.unwrap_or(0), 0);
    let al = usize::try_from(m.attachment.unwrap_or(0)).unwrap();
    assert!(al <= len - ml);
    let a = v.split_off(len - al);
    (v.split_off(ml), a)
}
fn exec<T: TSerializable>(addr: SocketAddr, serial: i64, name: &str, p: &T) -> i32 {
    let (body, a) = call(addr, serial, name, &[], binary(p));
    assert!(a.is_empty());
    Reply::decode(&*body).unwrap().status.unwrap().code
}
type Row = Vec<Option<String>>;
fn row(data: &[u8]) -> Row {
    let mut left = data;
    let mut out = vec![];
    while let Some((&n, rest)) = left.split_first() {
        if n == 251 {
            out.push(None);
            left = rest;
        } else {
            assert!(n < 251, "P1 contains no long strings");
            let (cell, next) = rest.split_at(n as usize);
            out.push(Some(std::str::from_utf8(cell).unwrap().into()));
            left = next;
        }
    }
    assert_eq!(out.len(), 3);
    out
}
fn check_rows(addr: SocketAddr, p: &TExecPlanFragmentParams) {
    let id = &p.params.as_ref().unwrap().fragment_instance_id;
    let req = Fetch {
        id: Id {
            hi: id.hi,
            lo: id.lo,
        },
    }
    .encode_to_vec();
    let mut rows = vec![];
    let mut end = false;
    for seq in 0..8 {
        let (body, a) = call(addr, 10 + seq, "fetch_data", &req, vec![]);
        let reply = FetchResult::decode(&*body).unwrap();
        assert_eq!(reply.status.code, 0);
        assert_eq!(reply.seq, Some(seq));
        if !a.is_empty() {
            let batch = TResultBatch::read_from_in_protocol(&mut TBinaryInputProtocol::new(
                Cursor::new(a),
                true,
            ))
            .unwrap();
            assert!(!batch.is_compressed);
            rows.extend(batch.rows.iter().map(|r| row(r)));
        }
        if reply.eos == Some(true) {
            end = true;
            break;
        }
    }
    assert!(end);
    rows.sort();
    let literal: Vec<Row> = vec![
        vec![Some("1".into()), Some("1".into()), Some("alpha".into())],
        vec![Some("2".into()), Some("0".into()), Some("beta".into())],
        vec![Some("3".into()), None, None],
    ];
    assert_eq!(rows, literal);
    let native: serde_json::Value = serde_json::from_slice(
        &fs::read(capture().join("capture/P1-default/oracle.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        native["columns"],
        serde_json::json!(["id", "flag", "payload"])
    );
    let mut expected: Vec<Row> = native["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|v| {
                    if v.is_null() {
                        None
                    } else if let Some(s) = v.as_str() {
                        Some(s.to_owned())
                    } else {
                        Some(v.as_i64().unwrap().to_string())
                    }
                })
                .collect()
        })
        .collect();
    expected.sort();
    assert_eq!(rows, expected);
}
fn capture() -> PathBuf {
    env::var_os("SIRIUS_TEST_CAPTURE")
        .expect("mount frozen FE capture")
        .into()
}
fn relocate(p: &mut TExecPlanFragmentParams, addr: SocketAddr) {
    for d in p.params.as_mut().unwrap().destinations.iter_mut().flatten() {
        for a in [&mut d.brpc_server, &mut d.deprecated_server]
            .into_iter()
            .flatten()
        {
            a.hostname = addr.ip().to_string();
        }
        d.brpc_server.as_mut().unwrap().port = i32::from(addr.port());
    }
    let bucket = env::var("SIRIUS_TEST_FROZEN_BUCKET").expect("frozen fixture namespace");
    let endpoint = format!("http://{}", address("SIRIUS_TEST_STORE_ADDR"));
    let replace = |x: &mut String| {
        *x = x.replace("s3://fixture-bucket-1/", &format!("s3://{bucket}/"));
    };
    for v in p
        .params
        .as_mut()
        .unwrap()
        .per_node_scan_ranges
        .values_mut()
        .flatten()
    {
        if let Some(path) = v
            .scan_range
            .hdfs_scan_range
            .as_mut()
            .and_then(|h| h.full_path.as_mut())
        {
            replace(path);
        }
    }
    for table in p
        .desc_tbl
        .iter_mut()
        .flat_map(|t| t.table_descriptors.iter_mut().flatten())
    {
        if let Some(loc) = table.file_table.as_mut().and_then(|t| t.location.as_mut()) {
            replace(loc);
        }
    }
    for n in &mut p.fragment.as_mut().unwrap().plan.as_mut().unwrap().nodes {
        let Some(h) = n.hdfs_scan_node.as_mut() else {
            continue;
        };
        let props = h
            .cloud_configuration
            .as_mut()
            .unwrap()
            .cloud_properties
            .as_mut()
            .unwrap();
        for (key, to) in [
            ("aws.s3.endpoint", endpoint.clone()),
            ("aws.s3.access_key", env::var("SIRIUS_TEST_ACCESS").unwrap()),
            ("aws.s3.secret_key", env::var("SIRIUS_TEST_SECRET").unwrap()),
        ] {
            let old = props[key].clone();
            assert!(!old.is_empty());
            for v in props.values_mut() {
                *v = v.replace(&old, &to);
            }
        }
    }
}
fn replay(batch: bool) {
    // Separate fresh CNs avoid replaying an already closed wire instance.
    let addr = address(if batch {
        "SIRIUS_TEST_BATCH_CN"
    } else {
        "SIRIUS_TEST_SINGLE_CN"
    });
    let mut root = fixture::params("P1-default", 0);
    let mut sender = fixture::params("P1-default", 1);
    for p in [&mut root, &mut sender] {
        relocate(p, addr);
    }
    if batch {
        // Keep distinct fragment plans in unique params; only the common descriptor is inherited.
        let common = root.clone();
        let mut unique = root.clone();
        unique.desc_tbl = None;
        let p = TExecBatchPlanFragmentsParams::new(Some(common), Some(vec![unique, sender]));
        assert_eq!(
            exec(addr, 1, "exec_batch_plan_fragments", &p),
            0,
            "two-member batch refused"
        );
    } else {
        let a = exec(addr, 1, "exec_plan_fragment", &root);
        let b = exec(addr, 2, "exec_plan_fragment", &sender);
        assert_eq!(
            (a, b),
            (0, 0),
            "two-member graph not admitted (check typed service disposition separately)"
        );
    }
    check_rows(addr, &root);
}
#[test]
fn q12_p1_default_first_root_dispatch_returns_before_sender_and_fetch_is_consumed() {
    replay(false);
}
#[test]
fn q12_p1_default_root_and_sender_in_one_real_batch() {
    replay(true);
}

#[test]
fn q13_switch_off_preserves_the_ordinary_local_files_result() {
    let addr = address("SIRIUS_TEST_OFF_CN");
    let mut p = fixture::params("P1-single", 0);
    assert_ne!(
        exec(addr, 1, "exec_plan_fragment", &p),
        0,
        "off lane admitted a lake scan"
    );
    let leaf = TExecPlanFragmentParams::read_from_in_protocol(&mut TBinaryInputProtocol::new(
        include_bytes!(
            "../crates/starrocks-plan-translator/tests/fixtures/2cn-files-group-by/leaf.bin"
        )
        .as_slice(),
        true,
    ))
    .unwrap();
    let ex = leaf.params.as_ref().unwrap();
    let mut range = ex
        .per_node_scan_ranges
        .values()
        .flatten()
        .chain(
            ex.node_to_per_driver_seq_scan_ranges
                .iter()
                .flat_map(|map| map.values())
                .flat_map(|seq| seq.values().flatten()),
        )
        .find(|v| v.scan_range.broker_scan_range.is_some())
        .unwrap()
        .clone();
    let b = range.scan_range.broker_scan_range.as_mut().unwrap();
    b.ranges.truncate(1);
    let file = capture().join("fixtures/p1.parquet");
    let size = fs::metadata(&file).unwrap().len() as i64;
    assert_eq!(size, 436);
    b.ranges[0].path = file.to_str().unwrap().into();
    b.ranges[0].start_offset = 0;
    b.ranges[0].size = size;
    b.ranges[0].file_size = Some(size);
    b.params.dest_tuple_id = 0;
    b.params.expr_of_dest_slot = None;
    let node = &mut p.fragment.as_mut().unwrap().plan.as_mut().unwrap().nodes[0];
    node.node_type = TPlanNodeType::FILE_SCAN_NODE;
    node.hdfs_scan_node = None;
    node.file_scan_node = Some(TFileScanNode::new(0, None, None, None));
    let ex = p.params.as_mut().unwrap();
    ex.per_node_scan_ranges.insert(0, vec![range]);
    ex.query_id.hi += 10;
    ex.fragment_instance_id.hi += 10;
    assert_eq!(exec(addr, 2, "exec_plan_fragment", &p), 0);
    check_rows(addr, &p);
}
