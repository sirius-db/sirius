// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#[cfg(any(feature = "testing", feature = "sirius-engine"))]
#[path = "../crates/starrocks-plan-translator/tests/fixtures/lake/fixture.rs"]
mod fixture;

#[cfg(feature = "sirius-engine")]
#[test]
fn t01_named_table_uses_the_independent_engine_name() {
    use substrait::proto::{plan_rel, read_rel, rel};
    let key = "P1-single";
    let t = starrocks_plan_translator::PlanTranslator::new()
        .translate_fragment_with_receipt(
            &fixture::params(key, 0),
            &fixture::host(),
            &fixture::ticket(key),
            Some(&fixture::receipt(key)),
        )
        .unwrap();
    let Some(plan_rel::RelType::Root(root)) = &t.plan.relations[0].rel_type else {
        panic!("not a root")
    };
    let mut node = root.input.as_ref().unwrap();
    loop {
        match node.rel_type.as_ref().unwrap() {
            rel::RelType::Project(p) => node = p.input.as_deref().unwrap(),
            rel::RelType::Read(r) => {
                let Some(read_rel::ReadType::NamedTable(table)) = &r.read_type else {
                    panic!("not a named read")
                };
                assert_eq!(
                    table.names,
                    [sirius_ffi::lake_scan_name(t.lake_scans[0].scan_id).unwrap()]
                );
                break;
            }
            _ => panic!("unexpected P1 relation"),
        }
    }
}

#[cfg(feature = "sirius-engine")]
#[test]
fn t06_real_constructor_merges_captured_d2_ranges_before_capability_validation() {
    use sirius_ffi::*;
    use starrocks_plan_translator::*;
    let name = "D2-pilot-single";
    let t = PlanTranslator::new()
        .translate_fragment_with_receipt(
            &fixture::params(name, 0),
            &fixture::host(),
            &fixture::ticket(name),
            Some(&fixture::receipt(name)),
        )
        .unwrap();
    assert_eq!(t.raw_ranges.len(), 28);
    assert_eq!(t.lake_scans.len(), 1);
    let s = &t.lake_scans[0];
    assert!(matches!(s.profile, LakeProfileKind::Iceberg));
    let version = |v: &Option<String>| {
        v.as_ref().map(|v| LakeVersion {
            kind: LakeVersionKind::StrongEtag,
            value: v.clone(),
        })
    };
    let scan = LakeScan {
        profile: LakeProfile::Iceberg,
        profile_version: 1,
        selector: String::new(),
        label: String::new(),
        columns: s
            .columns
            .iter()
            .map(|c| LakeColumn {
                name: c.name.clone(),
                nullable: c.nullable,
                ty: match c.ty {
                    LakeTypeKind::BigInt => LakeType::BigInt,
                    _ => panic!("unexpected D2 type"),
                },
                field_id: c.field_id,
                missing: match c.missing {
                    LakeMissingKind::Required => LakeMissing::Required,
                    _ => panic!("unexpected absence policy"),
                },
            })
            .collect(),
        files: s
            .files
            .iter()
            .map(|f| LakeFile {
                location: f.location.clone(),
                size: f.size,
                version: version(&f.strong_etag),
                ranges: match &f.ranges {
                    LakeRanges::Ranged(rs) => Some(rs.clone()),
                    LakeRanges::Whole => None,
                },
                row_count: f.row_count,
                delete_key: f.delete_key.clone(),
                visibility: match f.visibility {
                    LakeVisibilityKind::Listed => LakeVisibility::Listed,
                    _ => panic!("missing D2 visibility"),
                },
                deletes: f.deletes.clone(),
            })
            .collect(),
        delete_files: s
            .delete_files
            .iter()
            .map(|f| LakeDeleteFile {
                location: f.location.clone(),
                size: f.size,
                kind: match f.kind {
                    LakeDeleteKindKind::Position => LakeDeleteKind::Position,
                    _ => panic!("wrong delete content"),
                },
                version: version(&f.strong_etag),
            })
            .collect(),
    };
    let d = lake_scan_shape(&scan).unwrap();
    assert_eq!(d.files.len(), 1);
    assert_eq!(
        d.files[0].ranges.as_deref(),
        Some([(4, 2_223_224 - 4)].as_slice())
    );
    assert_eq!(d.files[0].deletes, [0]);
}

#[cfg(feature = "testing")]
mod service {
    use super::fixture;
    use arrow_array::{ArrayRef, Int64Array, RecordBatch};
    use prost::Message;
    use sirius_starrocks_cn::{AttemptId, BrpcServer, InstanceId, LakeHost, ReceiptDirectory};
    use sirius_starrocks_cn::{
        Completion, EngineCapability, FragmentExecutor, FragmentResult, QueueUsage, Submission,
        testing::ServiceAdapter,
    };
    use starrocks_plan_translator::*;
    use starrocks_thrift::data::{TGlobalDict, TResultBatch};
    use starrocks_thrift::{
        descriptors::TDescriptorTable,
        exprs::{TExpr, TExprNodeType, TFloatLiteral},
        internal_service::{TExecBatchPlanFragmentsParams, TExecPlanFragmentParams},
        types::TPrimitiveType,
    };
    use std::{
        fs,
        io::{self, Read, Write},
        net::TcpStream,
        process::Command,
        sync::{Arc, Mutex},
        thread,
        time::Duration,
    };
    use thrift::protocol::{TBinaryInputProtocol, TBinaryOutputProtocol, TSerializable};
    use tokio_util::sync::CancellationToken;
    use tracing_subscriber::fmt::MakeWriter;

    const NAME: &str = "P1-single";
    #[derive(Default, Debug)]
    struct Sink(Mutex<Vec<Vec<String>>>);
    impl FragmentExecutor for Sink {
        fn execute(&self, _: &TranslatedPlan) -> Result<FragmentResult, String> {
            panic!("lake error escaped through legacy execute")
        }
        fn submit(&self, s: Submission) -> Completion {
            self.0.lock().unwrap().push(
                s.plan
                    .lake_scans
                    .iter()
                    .flat_map(|scan| scan.files.iter().map(|f| f.location.clone()))
                    .collect(),
            );
            Completion::Done(FragmentResult::new(vec![]))
        }
        fn usage(&self) -> QueueUsage {
            QueueUsage {
                submissions: 0,
                submission_bytes: 0,
                built_unrun: 0,
                parked_bytes: 0,
            }
        }
    }
    struct Cap;
    impl EngineCapability for Cap {
        fn lake_abi(&self) -> Option<u32> {
            Some(1)
        }
    }

    #[test]
    fn directory_receipt_reaches_the_submission_and_its_rows() {
        #[derive(Debug, Default)]
        struct Worker(Mutex<Vec<(AttemptId, InstanceId)>>);
        impl FragmentExecutor for Worker {
            fn execute(&self, _: &TranslatedPlan) -> Result<FragmentResult, String> {
                panic!("expected a declared submission")
            }
            fn submit(&self, s: Submission) -> Completion {
                self.0.lock().unwrap().push((s.attempt, s.instance));
                assert_eq!(
                    s.plan.lake_scans[0].files[0].location,
                    "s3://fixture-bucket-1/plain/p1.parquet"
                );
                assert_eq!(
                    s.stores.unwrap().stores()[0].uri_prefix,
                    "s3://fixture-bucket-1/"
                );
                let values: ArrayRef = Arc::new(Int64Array::from(vec![73, 87]));
                Completion::Done(FragmentResult::new(vec![
                    RecordBatch::try_from_iter([("id", values)]).unwrap(),
                ]))
            }
            fn usage(&self) -> QueueUsage {
                QueueUsage::default()
            }
        }
        let p = fixture::params(NAME, 0);
        let exec = p.params.as_ref().unwrap();
        let id = InstanceId {
            hi: exec.fragment_instance_id.hi,
            lo: exec.fragment_instance_id.lo,
        };
        let ticket = AttemptId {
            query_hi: exec.query_id.hi,
            query_lo: exec.query_id.lo,
            epoch: 17,
        };
        let dir = tempfile::tempdir().unwrap();
        let worker = Arc::new(Worker::default());
        let service = ServiceAdapter::with_lake_host(
            worker.clone(),
            Arc::new(Cap),
            LakeHost {
                config: fixture::host(),
                epoch: ticket.epoch,
                receipts: Some(Arc::new(ReceiptDirectory::new(dir.path()))),
            },
        );
        service.set_lake_enabled(true);
        let absent = service.exec(&p);
        assert_ne!(absent.status_code, 0);
        assert_eq!(service.fetch(&id).0.status, absent);
        assert!(worker.0.lock().unwrap().is_empty());
        let mut evidence = fixture::receipt(NAME);
        evidence.attempt.epoch = ticket.epoch;
        fs::write(
            dir.path().join(ReceiptDirectory::manifest_name(&ticket)),
            evidence.to_manifest(),
        )
        .unwrap();
        assert_eq!(service.exec(&p).status_code, 0);
        assert_eq!(*worker.0.lock().unwrap(), [(ticket, id)]);
        let (fetched, bytes) = service.fetch(&id);
        assert_eq!(fetched.status.status_code, 0);
        let rows = TResultBatch::read_from_in_protocol(&mut TBinaryInputProtocol::new(
            bytes.as_slice(),
            true,
        ))
        .unwrap();
        assert_eq!(rows.rows, [b"\x0273".to_vec(), b"\x0287".to_vec()]);
    }
    #[derive(Clone, Default)]
    struct Capture(Arc<Mutex<Vec<u8>>>);
    impl<'a> MakeWriter<'a> for Capture {
        type Writer = Capture;
        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }
    impl Write for Capture {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    fn stamp(tag: &str, what: &str) -> String {
        format!("BOUNDARY_{tag}_{what}_731")
    }
    fn plant(p: &mut TExecPlanFragmentParams, tag: &str) {
        // The pinned file-table descriptor has no store properties or validator field.
        // Mark its real location, plus auxiliary descriptor strings; the actual credential
        // values go in the scan node's cloud configuration. Do not claim they are etags.
        let table = &mut p
            .desc_tbl
            .as_mut()
            .unwrap()
            .table_descriptors
            .as_mut()
            .unwrap()[0];
        let loc = format!("s3://fixture-bucket-1/{}", stamp(tag, "object"));
        let ft = table.file_table.as_mut().unwrap();
        ft.location = Some(loc.clone());
        let payload = ["access", "secret", "token", "object", "validator"]
            .map(|w| stamp(tag, w))
            .join(";");
        ft.columns.as_mut().unwrap()[0].default_value = Some(payload);
        let h = p.fragment.as_mut().unwrap().plan.as_mut().unwrap().nodes[0]
            .hdfs_scan_node
            .as_mut()
            .unwrap();
        let props = h
            .cloud_configuration
            .as_mut()
            .unwrap()
            .cloud_properties
            .as_mut()
            .unwrap();
        for (k, v) in [
            ("aws.s3.access_key", "access"),
            ("aws.s3.secret_key", "secret"),
            ("aws.s3.session_token", "token"),
        ] {
            props.insert(k.into(), stamp(tag, v));
        }
        p.params
            .as_mut()
            .unwrap()
            .per_node_scan_ranges
            .get_mut(&0)
            .unwrap()[0]
            .scan_range
            .hdfs_scan_range
            .as_mut()
            .unwrap()
            .full_path = Some(loc);
    }
    fn leaks(b: &[u8]) {
        for tag in ["common", "unique", "cached"] {
            for what in ["object", "access", "secret", "token", "validator"] {
                let needle = stamp(tag, what);
                assert!(
                    !b.windows(needle.len()).any(|v| v == needle.as_bytes()),
                    "leaked {tag}/{what}"
                );
            }
        }
    }

    // Use the generated transport metadata, not the adapter's already-decoded batch entry.
    #[allow(dead_code, clippy::all)]
    mod envelope {
        include!(concat!(env!("OUT_DIR"), "/brpc.rs"));
        pub mod policy {
            include!(concat!(env!("OUT_DIR"), "/brpc.policy.rs"));
        }
    }

    #[derive(Message)]
    struct BatchReply {
        #[prost(message, required, tag = "1")]
        status: sirius_starrocks_cn::testing::StatusPb,
    }

    fn send_batch(stream: &mut TcpStream, batch: &TExecBatchPlanFragmentsParams) -> BatchReply {
        use envelope::policy::{RpcMeta, RpcRequestMeta};
        let mut attachment = Vec::new();
        batch
            .write_to_out_protocol(&mut TBinaryOutputProtocol::new(&mut attachment, true))
            .unwrap();
        let meta = RpcMeta {
            request: Some(RpcRequestMeta {
                service_name: "PInternalService".into(),
                method_name: "exec_batch_plan_fragments".into(),
                ..Default::default()
            }),
            correlation_id: Some(71),
            attachment_size: Some(attachment.len().try_into().unwrap()),
            ..Default::default()
        }
        .encode_to_vec();
        // Empty PExecBatchPlanFragmentsRequest selects the default binary protocol.
        let total = u32::try_from(meta.len() + attachment.len()).unwrap();
        for bytes in [
            &b"PRPC"[..],
            &total.to_be_bytes(),
            &(meta.len() as u32).to_be_bytes(),
            &meta,
            &attachment,
        ] {
            stream.write_all(bytes).unwrap();
        }
        let mut header = [0; 12];
        stream.read_exact(&mut header).unwrap();
        assert_eq!(&header[..4], b"PRPC");
        let total = u32::from_be_bytes(header[4..8].try_into().unwrap()) as usize;
        let meta_size = u32::from_be_bytes(header[8..].try_into().unwrap()) as usize;
        assert!(meta_size <= total && total < 65536);
        let mut payload = vec![0; total];
        stream.read_exact(&mut payload).unwrap();
        let response = RpcMeta::decode(&payload[..meta_size]).unwrap();
        assert_eq!(response.correlation_id, Some(71));
        assert_eq!(response.response.unwrap().error_code.unwrap_or(0), 0);
        leaks(&payload);
        BatchReply::decode(&payload[meta_size..]).unwrap()
    }

    fn check_binary_batch() {
        let sink = Arc::new(Sink::default());
        let mut common = fixture::params(NAME, 0);
        plant(&mut common, "common");
        let mut evidence = fixture::receipt(NAME);
        let path = common
            .desc_tbl
            .as_ref()
            .unwrap()
            .table_descriptors
            .as_ref()
            .unwrap()[0]
            .file_table
            .as_ref()
            .unwrap()
            .location
            .clone()
            .unwrap();
        let ScanSource::PlainFiles { inventory, .. } = &mut evidence.scans[0].source else {
            unreachable!()
        };
        inventory[0].location.clone_from(&path);
        evidence.scans[0].ranges[0].location.clone_from(&path);
        let dir = tempfile::tempdir().unwrap();
        let ticket = AttemptId {
            query_hi: evidence.attempt.query_hi,
            query_lo: evidence.attempt.query_lo,
            epoch: evidence.attempt.epoch,
        };
        fs::write(
            dir.path().join(ReceiptDirectory::manifest_name(&ticket)),
            evidence.to_manifest(),
        )
        .unwrap();
        let server = BrpcServer::with_engine(
            sink.clone(),
            Arc::new(Cap),
            true,
            LakeHost {
                config: fixture::host(),
                epoch: ticket.epoch,
                receipts: Some(Arc::new(ReceiptDirectory::new(dir.path()))),
            },
        );
        let listener = BrpcServer::bind("127.0.0.1", 0).unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = CancellationToken::new();
        let done = stop.clone();
        let worker = thread::spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(server.serve_with_listener_shutdown(listener, done.cancelled_owned()))
                .unwrap()
        });
        let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let mut unique = common.clone();
        unique.desc_tbl = None;
        let batch =
            TExecBatchPlanFragmentsParams::new(Some(common.clone()), Some(vec![unique.clone()]));
        assert_eq!(send_batch(&mut stream, &batch).status.status_code, 0);
        assert_eq!(*sink.0.lock().unwrap(), [vec![path]]);
        unique
            .params
            .as_mut()
            .unwrap()
            .per_node_scan_ranges
            .get_mut(&0)
            .unwrap()[0]
            .has_more = Some(true);
        let batch = TExecBatchPlanFragmentsParams::new(Some(common), Some(vec![unique]));
        let refused = send_batch(&mut stream, &batch).status;
        assert_eq!(
            refused.error_msgs,
            ["fragment 0: declared scan refused: unsupported, cn_lake_unsupported_scan, phase 2"]
        );
        assert_eq!(sink.0.lock().unwrap().len(), 1);
        stop.cancel();
        worker.join().unwrap();
    }

    #[test]
    fn expression_literal_values_do_not_distinguish_fragment_dumps() {
        const CASE: &str = "service::expression_literal_values_do_not_distinguish_fragment_dumps";
        if std::env::var_os("LAKE_LITERAL_CHILD").is_none() {
            let dir = tempfile::tempdir().unwrap();
            let out = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", CASE])
                .env("LAKE_LITERAL_CHILD", "1")
                .env("SIRIUS_CN_DUMP_FRAGMENTS", dir.path())
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "literal child failed: {}",
                String::from_utf8_lossy(&out.stdout)
            );
            let dump =
                |i| fs::read_to_string(dir.path().join(format!("fragment-{i:04}.txt"))).unwrap();
            let boolean = dump(0);
            assert!(boolean.contains("TBoolLiteral {") && boolean.contains("value: <redacted>,"));
            assert!(
                boolean == dump(1),
                "changing only the boolean changed the dump"
            );
            let finite = dump(2);
            assert!(finite.contains("TFloatLiteral {"));
            for i in 3..=5 {
                assert!(finite == dump(i), "float payload changed dump {i}");
            }
            return;
        }
        let service = ServiceAdapter::with_lake_host(
            Arc::new(Sink::default()),
            Arc::new(Cap),
            LakeHost::default(),
        );
        let dispatch = |p: &TExecPlanFragmentParams| {
            assert!(
                service
                    .exec(p)
                    .error_msgs
                    .iter()
                    .any(|m| m.contains("cn_lake_missing_evidence"))
            );
        };
        let mut p = fixture::params("P2-pilot-single", 0);
        let bool_node = |p: &mut TExecPlanFragmentParams, b| {
            let node = p
                .fragment
                .as_mut()
                .unwrap()
                .plan
                .as_mut()
                .unwrap()
                .nodes
                .iter_mut()
                .filter_map(|n| n.conjuncts.as_mut())
                .flatten()
                .flat_map(|e| &mut e.nodes)
                .find(|n| n.node_type == TExprNodeType::BOOL_LITERAL)
                .unwrap();
            node.bool_literal.as_mut().unwrap().value = b;
            node.clone()
        };
        bool_node(&mut p, false);
        dispatch(&p);
        let mut float = bool_node(&mut p, true);
        dispatch(&p);
        // Use a separate DOUBLE output; keep the captured boolean predicate well-typed.
        float.node_type = TExprNodeType::FLOAT_LITERAL;
        float.bool_literal = None;
        float.type_.types.as_mut().unwrap()[0]
            .scalar_type
            .as_mut()
            .unwrap()
            .type_ = TPrimitiveType::DOUBLE;
        for n in [17.25, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut variant = p.clone();
            float.float_literal = Some(TFloatLiteral::new(n.into()));
            variant
                .fragment
                .as_mut()
                .unwrap()
                .output_exprs
                .as_mut()
                .unwrap()
                .push(TExpr::new(vec![float.clone()]));
            dispatch(&variant);
        }
        assert_eq!(service.counters().submits, 0);
    }

    #[test]
    fn dumped_fragment_hides_dictionary_bytes_and_nonstructural_map_keys() {
        const CASE: &str =
            "service::dumped_fragment_hides_dictionary_bytes_and_nonstructural_map_keys";
        if std::env::var_os("LAKE_DICT_CHILD").is_none() {
            let dir = tempfile::tempdir().unwrap();
            let result = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", CASE])
                .env("LAKE_DICT_CHILD", "1")
                .env("SIRIUS_CN_DUMP_FRAGMENTS", dir.path())
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "dictionary child failed: {}",
                String::from_utf8_lossy(&result.stdout)
            );
            let dump = fs::read_to_string(dir.path().join("fragment-0000.txt")).unwrap();
            assert!(
                dump.contains("TGlobalDict {")
                    && dump.contains("ann_params: Some(")
                    && dump.contains("region_map: Some(")
            );
            let field = |from: &str, until: &str| {
                dump.split_once(from)
                    .unwrap()
                    .1
                    .split_once(until)
                    .unwrap()
                    .0
            };
            let bytes = field("TGlobalDict {", "ids:");
            for byte in ["241,", "242,", "243,"] {
                assert!(!bytes.contains(byte), "exposed dictionary byte");
            }
            for marker in ["DICT_TEST_KEY", "DICT_TEST_VALUE", "871936521"] {
                assert!(
                    !dump.contains(marker),
                    "exposed a nonstructural key or value"
                );
            }
            assert!(dump.contains("per_node_scan_ranges: {") && dump.contains("0: ["));
            return;
        }
        let mut p = fixture::params(NAME, 0);
        let fragment = p.fragment.as_mut().unwrap();
        fragment.query_global_dicts = Some(vec![TGlobalDict::new(
            1,
            vec![vec![241, 242, 243]],
            vec![1],
            1,
        )]);
        fragment
            .cache_param
            .get_or_insert_with(Default::default)
            .region_map = Some([(871936521, "DICT_TEST_VALUE".into())].into());
        p.query_options
            .get_or_insert_with(Default::default)
            .ann_params = Some([("DICT_TEST_KEY".into(), "DICT_TEST_VALUE".into())].into());
        // Dumping precedes the refusal. No executor-generated dump or real store is involved.
        let service = ServiceAdapter::with_lake_host(
            Arc::new(Sink::default()),
            Arc::new(Cap),
            LakeHost::default(),
        );
        assert!(
            service
                .exec(&p)
                .error_msgs
                .iter()
                .any(|m| m.contains("cn_lake_missing_evidence"))
        );
        assert_eq!(service.counters().submits, 0);
    }
    #[test]
    fn t13_t16_binary_batch_cached_descriptors_dump_log_plan_and_refusal_are_separate_witnesses() {
        // Set environment only on a fresh process; never mutate libtest's process environment.
        if std::env::var_os("LAKE_CAPTURE_CHILD").is_none() {
            let dir = tempfile::tempdir().unwrap();
            let out=Command::new(std::env::current_exe().unwrap()).args(["--exact","service::t13_t16_binary_batch_cached_descriptors_dump_log_plan_and_refusal_are_separate_witnesses","--nocapture"])
                .env("LAKE_CAPTURE_CHILD","1").env("SIRIUS_CN_DUMP_FRAGMENTS",dir.path()).output().unwrap();
            assert!(out.status.success(), "service child failed");
            assert!(dir.path().join("reached").is_file());
            leaks(&out.stdout);
            leaks(&out.stderr);
            return;
        }
        let dir = std::path::PathBuf::from(std::env::var_os("SIRIUS_CN_DUMP_FRAGMENTS").unwrap());
        let trace = Capture::default();
        tracing::subscriber::set_global_default(
            tracing_subscriber::fmt()
                .with_writer(trace.clone())
                .with_ansi(false)
                .with_max_level(tracing::Level::TRACE)
                .finish(),
        )
        .unwrap();
        check_binary_batch();
        let sink = Arc::new(Sink::default());
        let adapter = ServiceAdapter::new(
            sink.clone(),
            Arc::new(Cap),
            Box::new(|p| {
                let n = p.backend_num.unwrap();
                let tag = match n {
                    1 => "common",
                    2 => "unique",
                    3..=5 => "cached",
                    _ => panic!("unknown fixture ticket"),
                };
                let table = &p
                    .desc_tbl
                    .as_ref()
                    .unwrap()
                    .table_descriptors
                    .as_ref()
                    .unwrap()[0];
                let received = table
                    .file_table
                    .as_ref()
                    .unwrap()
                    .location
                    .as_deref()
                    .unwrap();
                assert!(
                    received.ends_with(&stamp(tag, "object")),
                    "batch/cache resolved the wrong descriptor"
                );
                let mut r = fixture::receipt(NAME);
                let (hi, lo) = r.members[0].instance;
                r.scans[0].instance = (hi, lo + i64::from(n - 1));
                r.members[0].instance = r.scans[0].instance;
                if let ScanSource::PlainFiles { inventory, .. } = &mut r.scans[0].source {
                    inventory[0].location = received.into();
                    inventory[0].strong_etag = Some(format!("\"{}\"", stamp(tag, "validator")));
                }
                r.scans[0].ranges[0].location = received.into();
                PlanTranslator::new().translate_fragment_with_receipt(
                    p,
                    &fixture::host(),
                    &fixture::ticket(NAME),
                    Some(&r),
                )
            }),
        );
        adapter.set_lake_enabled(true);
        let mut common = fixture::params(NAME, 0);
        plant(&mut common, "common");
        let mut inherited = common.clone();
        inherited.desc_tbl = None;
        inherited.backend_num = Some(1);
        let mut local = fixture::params(NAME, 0);
        plant(&mut local, "unique");
        local.backend_num = Some(2);
        // These are distinct single-instance dispatches in full FE batch envelopes.
        for (i, mut unique) in [inherited, local].into_iter().enumerate() {
            unique.params.as_mut().unwrap().fragment_instance_id.lo += i as i64;
            let reply = adapter.exec_batch(&TExecBatchPlanFragmentsParams::new(
                Some(common.clone()),
                Some(vec![unique]),
            ));
            leaks(format!("{:?}", reply.error_msgs).as_bytes());
            assert_eq!(reply.status_code, 0);
        }
        let mut seed = fixture::params(NAME, 0);
        plant(&mut seed, "cached");
        seed.backend_num = Some(3);
        seed.params.as_mut().unwrap().fragment_instance_id.lo += 2;
        assert_eq!(adapter.exec(&seed).status_code, 0);
        let mut cached = seed.clone();
        cached.desc_tbl = Some(TDescriptorTable::new(None, vec![], None, Some(true)));
        cached.backend_num = Some(4);
        cached.params.as_mut().unwrap().fragment_instance_id.lo += 1;
        assert_eq!(adapter.exec(&cached).status_code, 0);
        assert_eq!(sink.0.lock().unwrap().len(), 4);
        cached
            .params
            .as_mut()
            .unwrap()
            .per_node_scan_ranges
            .get_mut(&0)
            .unwrap()[0]
            .has_more = Some(true);
        cached.backend_num = Some(5);
        cached.params.as_mut().unwrap().fragment_instance_id.lo += 1;
        let reply = adapter.exec(&cached);
        assert_ne!(reply.status_code, 0);
        assert!(!reply.error_msgs.is_empty());
        leaks(format!("{:?}", reply.error_msgs).as_bytes());
        assert_eq!(sink.0.lock().unwrap().len(), 4);
        let id = &cached.params.as_ref().unwrap().fragment_instance_id;
        let (fetch, bytes) = adapter.fetch(&sirius_starrocks_cn::InstanceId {
            hi: id.hi,
            lo: id.lo,
        });
        leaks(format!("{:?}", fetch.status.error_msgs).as_bytes());
        assert!(bytes.is_empty());
        let log = trace.0.lock().unwrap();
        assert!(String::from_utf8_lossy(&log).contains("fragment"));
        leaks(&log);
        let mut dumps = 0;
        let mut plans = 0;
        for ent in fs::read_dir(&dir).unwrap() {
            let path = ent.unwrap().path();
            if !path.is_file() {
                continue;
            }
            let b = fs::read(&path).unwrap();
            assert!(!b.is_empty());
            leaks(&b);
            if path.extension().is_some_and(|s| s == "substrait") {
                plans += 1;
            } else if path.extension().is_some_and(|s| s == "txt") {
                dumps += 1;
            }
        }
        assert!(
            plans >= 4 && dumps >= 5,
            "both successful and failed dispatches must hit the dump path"
        );
        fs::write(dir.join("reached"), b"ok").unwrap();
    }
}
