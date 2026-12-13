// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "sirius-engine")]

use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use sirius_starrocks_cn::{
    AttemptId, Completion, EngineCapability, FragmentExecutor, FragmentResult, InstanceId,
    QueueLimits, SiriusEngine, Submission,
};
use starrocks_plan_translator::*;
use std::{
    fs,
    path::Path,
    sync::{Arc, Mutex},
};
use substrait::proto::{
    NamedStruct, Plan, PlanRel, ReadRel, Rel, RelRoot, Type, plan_rel, read_rel, rel, r#type,
};

static GPU: Mutex<()> = Mutex::new(());
fn limits() -> QueueLimits {
    QueueLimits {
        submissions: 16,
        submission_bytes: 8 << 20,
        built_unrun: 16,
        parked_bytes: 8 << 20,
    }
}
fn engine(dir: &Path, limit: QueueLimits) -> Arc<SiriusEngine> {
    let path = dir.join("engine.yaml");
    fs::write(
        &path,
        format!(
            "{}\n  lake_scan:\n    enabled: true\n",
            include_str!("../../../test/cpp/scan/memory.yaml")
        ),
    )
    .unwrap();
    Arc::new(SiriusEngine::start_with_limits(Some(path), limit).unwrap())
}
fn parquet(dir: &Path, col: &str) -> String {
    parquet_rows(dir, col, vec![73, 87])
}
fn parquet_rows(dir: &Path, col: &str, rows: Vec<i64>) -> String {
    let file = dir.join(format!("{col}.parquet"));
    let values: ArrayRef = Arc::new(Int64Array::from(rows));
    let schema = Arc::new(Schema::new(vec![Field::new(col, DataType::Int64, true)]));
    let batch = RecordBatch::try_new(schema.clone(), vec![values]).unwrap();
    let mut writer = ArrowWriter::try_new(fs::File::create(&file).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    file.to_str().unwrap().into()
}
fn translation(path: &str, lake: bool) -> TranslatedPlan {
    use read_rel::local_files::{
        FileOrFiles,
        file_or_files::{FileFormat, ParquetReadOptions, PathType},
    };
    let kind = if lake {
        read_rel::ReadType::NamedTable(read_rel::NamedTable {
            names: vec![sirius_ffi::lake_scan_name(7).unwrap()],
            ..Default::default()
        })
    } else {
        read_rel::ReadType::LocalFiles(read_rel::LocalFiles {
            items: vec![FileOrFiles {
                path_type: Some(PathType::UriFile(path.into())),
                file_format: Some(FileFormat::Parquet(ParquetReadOptions {})),
                ..Default::default()
            }],
            ..Default::default()
        })
    };
    let schema = Some(NamedStruct {
        names: vec!["a".into()],
        r#struct: Some(r#type::Struct {
            types: vec![Type {
                kind: Some(r#type::Kind::I64(r#type::I64 {
                    nullability: r#type::Nullability::Nullable as i32,
                    type_variation_reference: 0,
                })),
            }],
            type_variation_reference: 0,
            nullability: r#type::Nullability::Required as i32,
        }),
    });
    let read = ReadRel {
        read_type: Some(kind),
        base_schema: schema,
        ..Default::default()
    };
    let plan = Plan {
        relations: vec![PlanRel {
            rel_type: Some(plan_rel::RelType::Root(RelRoot {
                names: vec!["a".into()],
                input: Some(Rel {
                    rel_type: Some(rel::RelType::Read(Box::new(read))),
                }),
            })),
        }],
        ..Default::default()
    };
    let mut t = TranslatedPlan {
        plan,
        output_names: vec!["a".into()],
        output_partition_columns: None,
        stream_inputs: vec![],
        lake_scans: vec![],
        store_properties: vec![],
        raw_ranges: vec![],
        output_stream: None,
    };
    if lake {
        t.lake_scans.push(LakeScanDecl {
            scan_id: 7,
            profile: LakeProfileKind::ParquetFiles,
            columns: vec![LakeColumnDecl {
                name: "a".into(),
                ty: LakeTypeKind::BigInt,
                nullable: true,
                field_id: None,
                missing: LakeMissingKind::Required,
            }],
            delete_files: vec![],
            files: vec![LakeFileDecl {
                location: path.into(),
                size: fs::metadata(path).unwrap().len(),
                strong_etag: None,
                ranges: LakeRanges::Whole,
                row_count: None,
                delete_key: None,
                visibility: LakeVisibilityKind::NotDeclared,
                deletes: vec![],
            }],
        });
    }
    t
}
fn attempt(n: i64) -> AttemptId {
    AttemptId {
        query_hi: 5,
        query_lo: n,
        epoch: 1,
    }
}
fn submission(n: i64, p: Arc<TranslatedPlan>) -> Submission {
    Submission {
        attempt: attempt(n),
        instance: InstanceId { hi: 6, lo: n },
        stores: None,
        plan: p,
    }
}
fn values(r: &FragmentResult) -> Vec<i64> {
    let mut rows: Vec<_> = r
        .batches()
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .iter()
                .map(Option::unwrap)
        })
        .collect();
    rows.sort_unstable();
    rows
}
fn done(c: Completion) {
    let Completion::Done(r) = c else {
        panic!("worker did not complete")
    };
    assert_eq!(values(&r), [73, 87]);
}
fn zero(e: &SiriusEngine) {
    let u = e.usage();
    assert_eq!(
        (
            u.submissions,
            u.submission_bytes,
            u.built_unrun,
            u.parked_bytes
        ),
        (0, 0, 0, 0)
    );
}

#[test]
fn b01_b02_b05_direct_worker_legacy_control_and_real_abi() {
    let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let path = parquet(dir.path(), "a");
    let ctrl = translation(&path, false);
    let mut malformed = translation(&path, false);
    malformed.plan = Plan::default();
    let cfg = dir.path().join("legacy.yaml");
    fs::write(&cfg, include_str!("../../../test/cpp/scan/memory.yaml")).unwrap();
    let legacy = {
        let mut c = sirius_ffi::SiriusContext::from_config_file(&cfg).unwrap();
        c.execute_substrait(&malformed.to_substrait_bytes())
            .unwrap_err()
            .to_string()
    };
    let e = engine(dir.path(), limits());
    assert_eq!(e.lake_abi(), Some(1));
    assert_eq!(values(&e.execute(&ctrl).unwrap()), [73, 87]);
    assert_eq!(e.execute(&malformed).unwrap_err(), legacy);
    done(e.submit(submission(1, Arc::new(translation(&path, true)))));
    zero(&e);
}

#[cfg(feature = "testing")]
mod held {
    use super::*;
    use sirius_starrocks_cn::{
        QueueUsage, Stage, StoreSetHandle, SubmissionObserver,
        testing::{ServiceAdapter, Witness, witness},
    };
    use starrocks_thrift::{
        data::TResultBatch,
        internal_service::{TExecBatchPlanFragmentsParams, TExecPlanFragmentParams},
        types::TUniqueId,
    };
    use std::{
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };
    use thrift::protocol::{TBinaryInputProtocol, TSerializable};

    fn wait(mut condition: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !condition() {
            assert!(
                Instant::now() < deadline,
                "worker transition was not reached"
            );
            thread::yield_now();
        }
    }
    struct Release<'a>(&'a Witness);
    impl Drop for Release<'_> {
        fn drop(&mut self) {
            self.0.release();
        }
    }
    fn is_engine(o: &LakeOutcome, class: LakeClassKind, name: &str, phase: u8) {
        assert!(std::mem::discriminant(&o.class) == std::mem::discriminant(&class));
        assert_eq!(o.phase, phase);
        let ReasonCode::Engine(num) = &o.reason else {
            panic!("lost engine domain")
        };
        assert!(
            sirius_ffi::lake_compiled_reasons()
                .iter()
                .any(|(n, s, _)| n == num && s == name)
        );
    }
    fn task(e: &Arc<SiriusEngine>, sub: Submission) -> mpsc::Receiver<Completion> {
        let (tx, rx) = mpsc::channel();
        let e = e.clone();
        thread::spawn(move || {
            let _ = tx.send(e.submit(sub));
        });
        rx
    }
    fn recv(rx: mpsc::Receiver<Completion>) -> Completion {
        rx.recv_timeout(Duration::from_secs(15))
            .expect("bounded worker completion")
    }
    fn parked(e: &SiriusEngine, w: &Witness, kind: u8) -> bool {
        match kind {
            0 | 1 => matches!(w.stage(), Some(Stage::Admitted)),
            2 => {
                e.usage().built_unrun > 0
                    && matches!(w.stage(), Some(Stage::BuildCommitted | Stage::Prepared))
            }
            _ => e.usage().parked_bytes > 0 && matches!(w.stage(), Some(Stage::Ran)),
        }
    }
    fn hold(w: &Witness, kind: u8) {
        w.hold_before(match kind {
            0 | 1 => Stage::BuildCommitted,
            2 => Stage::Ran,
            _ => Stage::Delivered,
        });
    }
    #[test]
    fn b03_b08_each_reservation_refuses_a_second_owner_then_drains_and_readmits() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let path = parquet(dir.path(), "a");
        let p = Arc::new(translation(&path, true));
        for kind in 0..4 {
            // Measure one identical submission's charge while held. The limit is a supplied test budget.
            let charge = {
                let e = engine(dir.path(), limits());
                let w = witness(&e, &attempt(1));
                hold(&w, kind);
                let rx = task(&e, submission(1, p.clone()));
                let _release = Release(&w);
                wait(|| parked(&e, &w, kind));
                let usage = e.usage();
                w.release();
                done(recv(rx));
                zero(&e);
                usage
            };
            let mut cap = limits();
            match kind {
                0 => cap.submissions = 1,
                1 => {
                    assert!(charge.submission_bytes > 0);
                    cap.submission_bytes = charge.submission_bytes
                }
                2 => cap.built_unrun = 1,
                _ => {
                    assert!(charge.parked_bytes > 0);
                    cap.parked_bytes = charge.parked_bytes
                }
            };
            let e = engine(dir.path(), cap);
            let w = witness(&e, &attempt(2));
            hold(&w, kind);
            let (input, decoded) = if kind == 1 {
                let mut roomy = translation(&path, true);
                roomy.plan.relations.reserve(4096);
                assert_eq!(roomy.to_substrait_bytes(), p.to_substrait_bytes());
                let input = Arc::new(roomy);
                let decoded = Arc::downgrade(&input);
                (input, Some(decoded))
            } else {
                (Arc::clone(&p), None)
            };
            let first = task(&e, submission(2, input));
            let _release = Release(&w);
            wait(|| parked(&e, &w, kind));
            let snapshot = e.usage();
            if let Some(decoded) = decoded {
                assert_eq!(snapshot.submission_bytes, charge.submission_bytes);
                // Admitted precedes encoding on the sender; the worker cannot finish while held.
                wait(|| decoded.strong_count() == 0);
            }
            assert_eq!(snapshot.submissions, 1);
            assert!(snapshot.submission_bytes > 0);
            if kind < 2 {
                assert_eq!((snapshot.built_unrun, snapshot.parked_bytes), (0, 0));
            }
            let Completion::Refused(o) = recv(task(&e, submission(3, p.clone()))) else {
                panic!("limit did not refuse before acceptance")
            };
            assert!(matches!(o.class, LakeClassKind::Failed));
            assert_eq!(o.phase, 1);
            let ReasonCode::Cn(r) = o.reason else {
                panic!("worker bound took an engine ABI number")
            };
            assert_eq!(r.0, CnReason::PROCESS_LIMIT.0);
            let u = e.usage();
            assert_eq!(
                (
                    u.submissions,
                    u.submission_bytes,
                    u.built_unrun,
                    u.parked_bytes
                ),
                (
                    snapshot.submissions,
                    snapshot.submission_bytes,
                    snapshot.built_unrun,
                    snapshot.parked_bytes
                )
            );
            w.release();
            done(recv(first));
            zero(&e);
            done(e.submit(submission(4, p.clone())));
            zero(&e);
        }
    }
    #[test]
    fn b04_b06_real_worker_latches_acceptance_and_the_checked_store() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let e = engine(dir.path(), limits());
        let good = parquet(dir.path(), "a");
        let wrong = parquet(dir.path(), "private_field_sentinel");
        let set = StoreSetHandle::checked(&[StoreProperties::new(
            "http://127.0.0.1:10001",
            "region",
            "fixture-key",
            "fixture-secret",
            "s3://worker/allowed/",
        )])
        .unwrap();
        for n in 0..5 {
            let mut p = translation(if n == 2 { &wrong } else { &good }, true);
            if n == 0 {
                p.lake_scans[0].files[0].location = "s3://worker/other/key".into();
            }
            let mut sub = submission(n, Arc::new(p));
            sub.stores = Some(set.clone());
            let w = witness(&e, &sub.attempt);
            if n == 1 {
                w.fail_next_build_commit();
            }
            if n == 3 {
                w.fail_next_run_commit();
            }
            if n >= 2 {
                w.hold_before(Stage::Ran);
            }
            let rx = task(&e, sub);
            let _release = Release(&w);
            if n >= 2 {
                wait(|| matches!(w.stage(), Some(Stage::BuildCommitted | Stage::Prepared)));
                assert!(Arc::ptr_eq(&w.bound_store().unwrap(), &set));
                assert_eq!(w.factory_calls_on_worker(), 0);
                w.release();
            }
            match (n, recv(rx)) {
                (0, Completion::Refused(o)) => is_engine(
                    &o,
                    LakeClassKind::Unsupported,
                    "lake_location_out_of_scope",
                    2,
                ),
                (1, Completion::Refused(o)) => {
                    is_engine(&o, LakeClassKind::Failed, "lake_commit", 2)
                }
                (2, Completion::AcceptedFailure(o)) => {
                    is_engine(&o, LakeClassKind::Failed, "lake_file_schema", 4)
                }
                (3, Completion::AcceptedFailure(o)) => {
                    is_engine(&o, LakeClassKind::Failed, "lake_commit", 4)
                }
                (4, c) => done(c),
                _ => panic!("completion crossed the commit boundary"),
            }
            if n < 2 {
                assert!(!matches!(
                    w.stage(),
                    Some(Stage::BuildCommitted | Stage::Prepared | Stage::Ran | Stage::Delivered)
                ));
            }
            zero(&e);
        }
    }

    fn params(n: i64) -> TExecPlanFragmentParams {
        let mut p = TExecPlanFragmentParams::read_from_in_protocol(&mut TBinaryInputProtocol::new(
            include_bytes!(
                "../crates/starrocks-plan-translator/tests/fixtures/2cn-files-group-by/gather.bin"
            )
            .as_slice(),
            true,
        ))
        .unwrap();
        let ids = p.params.as_mut().unwrap();
        ids.fragment_instance_id = TUniqueId::new(6, n);
        ids.query_id = TUniqueId::new(5, n);
        p
    }
    // Record the *actual* service ticket before delegating, rather than guessing the adapter's epoch.
    struct Forward {
        engine: Arc<SiriusEngine>,
        observed: Mutex<Option<Arc<Witness>>>,
        pause: bool,
    }
    impl Forward {
        fn observe(&self, s: &Submission) {
            let w = Arc::new(witness(&self.engine, &s.attempt));
            if self.pause {
                w.hold_before(Stage::Ran);
            }
            *self.observed.lock().unwrap() = Some(w);
        }
    }
    impl std::fmt::Debug for Forward {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("observed worker")
        }
    }
    impl FragmentExecutor for Forward {
        fn execute(&self, p: &TranslatedPlan) -> std::result::Result<FragmentResult, String> {
            self.engine.execute(p)
        }
        fn usage(&self) -> QueueUsage {
            self.engine.usage()
        }
        fn submit(&self, s: Submission) -> Completion {
            self.observe(&s);
            self.engine.submit(s)
        }
        fn submit_observed(
            &self,
            s: Submission,
            observer: Arc<dyn SubmissionObserver>,
        ) -> Completion {
            self.observe(&s);
            self.engine.submit_observed(s, observer)
        }
    }
    fn attachment(service: &ServiceAdapter, id: i64) {
        assert_attachment(service, id, &["73", "87"]);
    }

    fn assert_attachment(service: &ServiceAdapter, id: i64, expected: &[&str]) {
        let (wire, attachment) = service.fetch(&InstanceId { hi: 6, lo: id });
        assert_eq!(wire.status.status_code, 0);
        let rows = TResultBatch::read_from_in_protocol(&mut TBinaryInputProtocol::new(
            attachment.as_slice(),
            true,
        ))
        .unwrap();
        let mut vals: Vec<_> = rows
            .rows
            .iter()
            .map(|r| {
                assert_eq!(r[0] as usize, r.len() - 1);
                std::str::from_utf8(&r[1..]).unwrap()
            })
            .collect();
        vals.sort();
        assert_eq!(vals.as_slice(), expected);
        let (end, rest) = service.fetch(&InstanceId { hi: 6, lo: id });
        assert_eq!(end.eos, Some(true));
        assert!(rest.is_empty());
    }
    #[test]
    fn b07_single_batch_and_encoder_observe_the_real_worker_and_service_separately() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let e = engine(dir.path(), limits());
        let ok = parquet(dir.path(), "a");
        let wrong = parquet(dir.path(), "private_field_sentinel");
        let forward = Arc::new(Forward {
            engine: e.clone(),
            observed: Mutex::new(None),
            pause: false,
        });
        let service = ServiceAdapter::new(
            forward.clone(),
            e.clone(),
            Box::new(move |p| {
                assert!(p.desc_tbl.is_some());
                let n = p.params.as_ref().unwrap().fragment_instance_id.lo;
                Ok(translation(if n == 3 { &wrong } else { &ok }, true))
            }),
        );
        service.set_lake_enabled(true);
        assert_eq!(service.exec(&params(1)).status_code, 0);
        attachment(&service, 1);
        let common = params(2);
        let mut unique = params(2);
        unique.desc_tbl = None;
        assert_eq!(
            service
                .exec_batch(&TExecBatchPlanFragmentsParams::new(
                    Some(common),
                    Some(vec![unique])
                ))
                .status_code,
            0
        );
        attachment(&service, 2);
        for n in [3, 4] {
            let id = InstanceId { hi: 6, lo: n };
            if n == 4 {
                service.fail_next_encoding(&id);
            }
            let dispatch = service.exec(&params(n));
            let (wire, bytes) = service.fetch(&id);
            assert!(dispatch.status_code != 0 || wire.status.status_code != 0);
            assert!(bytes.is_empty());
            for msg in dispatch.error_msgs.iter().chain(&wire.status.error_msgs) {
                assert!(!msg.contains("private_field_sentinel"));
                assert!(!msg.contains(dir.path().to_str().unwrap()));
            }
            let Some(Completion::AcceptedFailure(o)) = service.disposition(&id) else {
                panic!("missing post-service disposition")
            };
            let terminal = forward
                .observed
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .terminal();
            if n == 3 {
                is_engine(&o, LakeClassKind::Failed, "lake_file_schema", 4);
                is_engine(
                    &terminal.unwrap().unwrap_err(),
                    LakeClassKind::Failed,
                    "lake_file_schema",
                    4,
                );
            } else {
                assert!(matches!(terminal, Some(Ok(()))));
                assert!(matches!(o.class, LakeClassKind::Failed));
                assert_eq!(o.phase, 4);
                let ReasonCode::Cn(r) = o.reason else {
                    panic!("real encoder error misclassified")
                };
                assert_eq!(r.0, CnReason::RESULT_ENCODING.0);
            }
        }
    }
    #[test]
    fn b09_disable_affects_new_submission_not_the_accepted_one() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let e = engine(dir.path(), limits());
        let forward = Arc::new(Forward {
            engine: e.clone(),
            observed: Mutex::new(None),
            pause: true,
        });
        let p = parquet(dir.path(), "a");
        let service = Arc::new(ServiceAdapter::new(
            forward.clone(),
            e.clone(),
            Box::new(move |_| Ok(translation(&p, true))),
        ));
        service.set_lake_enabled(true);
        let (tx, rx) = mpsc::channel();
        let s = service.clone();
        thread::spawn(move || {
            let _ = tx.send(s.exec(&params(1)));
        });
        wait(|| forward.observed.lock().unwrap().is_some());
        let w = forward.observed.lock().unwrap().as_ref().unwrap().clone();
        let _release = Release(&w);
        wait(|| matches!(w.stage(), Some(Stage::BuildCommitted | Stage::Prepared)));
        service.set_lake_enabled(false);
        let (tx2, rx2) = mpsc::channel();
        let s = service.clone();
        thread::spawn(move || {
            let _ = tx2.send(s.exec(&params(2)));
        });
        assert_ne!(
            rx2.recv_timeout(Duration::from_secs(10))
                .unwrap()
                .status_code,
            0
        );
        let Some(Completion::Refused(o)) = service.disposition(&InstanceId { hi: 6, lo: 2 }) else {
            panic!("new work admitted after disable")
        };
        is_engine(&o, LakeClassKind::Unsupported, "lake_disabled", 1);
        w.release();
        let wire = rx.recv_timeout(Duration::from_secs(15)).unwrap();
        let id = InstanceId { hi: 6, lo: 1 };
        match service.disposition(&id) {
            Some(Completion::Done(_)) => {
                assert_eq!(wire.status_code, 0);
                attachment(&service, 1);
            }
            Some(Completion::AcceptedFailure(o)) => {
                is_engine(&o, LakeClassKind::Cancelled, "lake_cancelled", o.phase)
            }
            _ => panic!("accepted work lost its disposition"),
        }
        assert_eq!(service.counters().executes, 0);
        zero(&e);
    }

    #[test]
    fn a_file_validator_larger_than_the_entire_queue_is_refused_before_enqueue() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let path = parquet(dir.path(), "a");
        let mut p = translation(&path, true);
        let mut cap = limits();
        cap.submission_bytes = 1024;
        let e = engine(dir.path(), cap);
        p.lake_scans[0].files[0].strong_etag = Some(format!("\"{}\"", "x".repeat(2048)));
        let w = witness(&e, &attempt(10));
        let completion = e.submit(submission(10, Arc::new(p)));
        zero(&e);
        assert!(
            matches!(
                completion,
                Completion::Refused(LakeOutcome {
                    class: LakeClassKind::Failed,
                    reason: ReasonCode::Cn(CnReason::PROCESS_LIMIT),
                    phase: 1
                })
            ),
            "completion: {completion:?}; stage: {:?}",
            w.stage()
        );
        assert_eq!(w.stage(), None);
    }

    #[test]
    fn an_early_build_refusal_does_not_move_its_injected_fault_to_the_next_attempt() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let path = parquet(dir.path(), "a");
        let e = engine(dir.path(), limits());
        let good = translation(&path, true);
        let mut bad = translation(&path, true);
        bad.lake_scans[0].scan_id = 8;
        witness(&e, &attempt(11)).fail_next_build_commit();
        let Completion::Refused(o) = e.submit(submission(11, Arc::new(bad))) else {
            panic!("build unexpectedly accepted")
        };
        assert!(matches!(o.class, LakeClassKind::Invalid));
        let next = e.submit(submission(12, Arc::new(good)));
        assert!(
            matches!(next, Completion::Done(_)),
            "next attempt: {next:?}"
        );
    }

    #[test]
    fn a_completed_unfetched_service_result_keeps_a_parked_share() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let path = parquet(dir.path(), "a");
        let e = engine(dir.path(), limits());
        let service = ServiceAdapter::new(
            e.clone(),
            e.clone(),
            Box::new(move |_| Ok(translation(&path, true))),
        );
        service.set_lake_enabled(true);
        assert_eq!(service.exec(&params(20)).status_code, 0);
        let retained = e.usage().parked_bytes;
        attachment(&service, 20);
        zero(&e);
        assert!(
            retained > 0,
            "the service still held the two rows for fetch"
        );
    }

    #[test]
    fn a_failed_redispatch_cannot_deliver_rows_of_an_older_instance() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let path = parquet(dir.path(), "a");
        let e = engine(dir.path(), limits());
        let service = ServiceAdapter::new(
            e.clone(),
            e.clone(),
            Box::new(move |_| Ok(translation(&path, true))),
        );
        service.set_lake_enabled(true);
        assert_eq!(service.exec(&params(21)).status_code, 0);
        service.set_lake_enabled(false);
        let mut retry = params(21);
        retry.params.as_mut().unwrap().query_id.lo = 22;
        let dispatch = service.exec(&retry);
        assert_ne!(dispatch.status_code, 0);
        let (fetch, rows) = service.fetch(&InstanceId { hi: 6, lo: 21 });
        assert!(
            rows.is_empty() && fetch.status.status_code != 0,
            "old attachment length {}, status {}",
            rows.len(),
            fetch.status.status_code
        );
    }

    #[test]
    fn a_service_checked_store_reaches_the_worker_without_a_second_factory_and_drains() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let e = engine(dir.path(), limits());
        let path = parquet(dir.path(), "a");
        let forward = Arc::new(Forward {
            engine: e.clone(),
            observed: Mutex::new(None),
            pause: false,
        });
        let service = ServiceAdapter::new(
            forward.clone(),
            e.clone(),
            Box::new(move |_| {
                let mut p = translation(&path, true);
                p.store_properties.push(StoreProperties::new(
                    "http://localhost:9000",
                    "region",
                    "access",
                    "secret",
                    "s3://fixture/prefix/",
                ));
                Ok(p)
            }),
        );
        service.set_lake_enabled(true);
        assert_eq!(service.exec(&params(23)).status_code, 0);
        attachment(&service, 23);
        let w = forward.observed.lock().unwrap().take().unwrap();
        let handle = w.bound_store().unwrap();
        assert_eq!(handle.stores()[0].uri_prefix, "s3://fixture/prefix/");
        assert_eq!(w.factory_calls_on_worker(), 0);
        let weak = Arc::downgrade(&handle);
        drop((handle, w, service, forward));
        let barrier = parquet(dir.path(), "a");
        assert_eq!(
            values(&e.execute(&translation(&barrier, false)).unwrap()),
            [73, 87]
        );
        zero(&e);
        assert!(
            weak.upgrade().is_none(),
            "unobserved completed attempt still owns its store"
        );
    }

    #[test]
    fn an_engine_with_lake_disabled_refuses_at_the_service_gate() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let cfg = dir.path().join("disabled.yaml");
        fs::write(
            &cfg,
            format!(
                "{}\n  lake_scan:\n    enabled: false\n",
                include_str!("../../../test/cpp/scan/memory.yaml")
            ),
        )
        .unwrap();
        let e = Arc::new(SiriusEngine::start(Some(cfg)).unwrap());
        let path = parquet(dir.path(), "a");
        let direct = submission(53, Arc::new(translation(&path, true)));
        let w = witness(&e, &direct.attempt);
        let Completion::Refused(o) = e.submit(direct) else {
            panic!("the direct call must refuse before admission")
        };
        is_engine(&o, LakeClassKind::Unsupported, "lake_disabled", 1);
        assert_eq!(w.stage(), None);
        zero(&e);
        let service = ServiceAdapter::new(
            e.clone(),
            e.clone(),
            Box::new(move |_| Ok(translation(&path, true))),
        );
        service.set_lake_enabled(true);
        assert_ne!(service.exec(&params(24)).status_code, 0);
        let Some(Completion::Refused(o)) = service.disposition(&InstanceId { hi: 6, lo: 24 })
        else {
            panic!("no refusal")
        };
        is_engine(&o, LakeClassKind::Unsupported, "lake_disabled", 1);
        let c = service.counters();
        assert_eq!(
            (c.declarations_emitted, c.enqueued, c.submits, c.executes),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn queue_observer_counts_no_enqueue_for_a_worker_reservation_refusal() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let mut cap = limits();
        cap.submissions = 0;
        let e = engine(dir.path(), cap);
        let path = parquet(dir.path(), "a");
        let service = ServiceAdapter::new(
            e.clone(),
            e.clone(),
            Box::new(move |_| Ok(translation(&path, true))),
        );
        service.set_lake_enabled(true);
        assert_ne!(service.exec(&params(25)).status_code, 0);
        assert!(matches!(
            service.disposition(&InstanceId { hi: 6, lo: 25 }),
            Some(Completion::Refused(LakeOutcome {
                class: LakeClassKind::Failed,
                reason: ReasonCode::Cn(CnReason::PROCESS_LIMIT),
                phase: 1
            }))
        ));
        zero(&e);
        let c = service.counters();
        assert_eq!((c.submits, c.enqueued), (1, 0));
    }

    #[test]
    fn a_result_larger_than_the_remaining_runtime_share_fails_after_acceptance() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let path = parquet(dir.path(), "a");
        let p = Arc::new(translation(&path, true));
        let mut cap = limits();
        {
            let e = engine(dir.path(), cap);
            let Completion::Done(r) = e.submit(submission(30, p.clone())) else {
                panic!("expected rows")
            };
            assert_eq!(values(&r), [73, 87]);
            cap.parked_bytes = e.usage().parked_bytes;
            let copy = r.clone();
            drop(r);
            assert_eq!(e.usage().parked_bytes, cap.parked_bytes);
            drop(copy);
            zero(&e);
        }
        assert!(cap.parked_bytes > 1);
        cap.parked_bytes -= 1;
        let e = engine(dir.path(), cap);
        let c = e.submit(submission(31, p));
        assert!(matches!(
            c,
            Completion::AcceptedFailure(LakeOutcome {
                class: LakeClassKind::Failed,
                reason: ReasonCode::Cn(CnReason::PROCESS_LIMIT),
                phase: 4
            })
        ));
        zero(&e);
    }

    #[test]
    fn duplicate_preserves_the_held_dispatch_and_its_waiting_fetch() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let e = engine(dir.path(), limits());
        let forward = Arc::new(Forward {
            engine: e.clone(),
            observed: Mutex::new(None),
            pause: true,
        });
        let path = parquet(dir.path(), "a");
        let service = Arc::new(ServiceAdapter::new(
            forward.clone(),
            e.clone(),
            Box::new(move |p| {
                Ok(translation(
                    &path,
                    p.params.as_ref().unwrap().query_id.lo == 40,
                ))
            }),
        ));
        service.set_lake_enabled(true);
        let first = service.clone();
        let dispatch = thread::spawn(move || first.exec(&params(40)));
        wait(|| forward.observed.lock().unwrap().is_some());
        let w = forward.observed.lock().unwrap().as_ref().unwrap().clone();
        let _release = Release(&w);
        wait(|| w.stage() == Some(Stage::Prepared));
        let (start, started) = mpsc::sync_channel(0);
        let (done, result) = mpsc::channel();
        let reader = service.clone();
        thread::spawn(move || {
            start.send(()).unwrap();
            attachment(&reader, 40);
            let _ = done.send(());
        });
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        let second = service.clone();
        let (reply, duplicate) = mpsc::channel();
        thread::spawn(move || {
            let _ = reply.send(second.exec(&params(40)));
        });
        let wire = duplicate.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            wire.status_code,
            starrocks_thrift::status_code::TStatusCode::INVALID_ARGUMENT.0
        );
        let msg = wire.error_msgs.join(" ");
        assert!(msg.contains("cn_lake_duplicate_instance") && msg.contains("phase 1"));
        let mut ordinary = params(40);
        ordinary.params.as_mut().unwrap().query_id.lo = 900;
        let second = service.clone();
        let (send, received) = mpsc::channel();
        thread::spawn(move || {
            let _ = send.send(second.exec(&ordinary));
        });
        let wire = received.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            wire.status_code,
            starrocks_thrift::status_code::TStatusCode::INTERNAL_ERROR.0
        );
        assert!(
            wire.error_msgs
                .join(" ")
                .contains("is being dispatched with declared scans")
        );
        assert_eq!(service.counters().executes, 0);
        assert!(service.disposition(&InstanceId { hi: 6, lo: 40 }).is_none());
        assert_eq!(
            result.recv_timeout(Duration::from_millis(100)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        w.release();
        result.recv_timeout(Duration::from_secs(15)).unwrap();
        assert_eq!(dispatch.join().unwrap().status_code, 0);
        zero(&e);
    }

    #[test]
    fn replacement_keeps_only_the_new_rows_and_their_share() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let e = engine(dir.path(), limits());
        let other = tempfile::tempdir().unwrap();
        let first = parquet(dir.path(), "a");
        let next = parquet_rows(other.path(), "a", vec![901]);
        let service = ServiceAdapter::new(
            e.clone(),
            e.clone(),
            Box::new(move |p| {
                let path = if p.params.as_ref().unwrap().query_id.lo == 41 {
                    &first
                } else {
                    &next
                };
                Ok(translation(path, true))
            }),
        );
        service.set_lake_enabled(true);
        let mut replacement = params(41);
        replacement.params.as_mut().unwrap().query_id.lo = 42;
        assert_eq!(service.exec(&replacement).status_code, 0);
        let one = e.usage().parked_bytes;
        assert!(one > 0);
        assert_attachment(&service, 41, &["901"]);
        assert_eq!(service.exec(&params(41)).status_code, 0);
        assert!(e.usage().parked_bytes > 0);
        assert_eq!(service.exec(&replacement).status_code, 0);
        assert_eq!(e.usage().parked_bytes, one);
        assert_attachment(&service, 41, &["901"]);
        zero(&e);
    }

    #[test]
    fn encoded_share_denied_after_arrow_succeeds() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let path = parquet(dir.path(), "a");
        let mut cap = limits();
        {
            let e = engine(dir.path(), cap);
            let Completion::Done(rows) =
                e.submit(submission(43, Arc::new(translation(&path, true))))
            else {
                panic!("expected worker rows")
            };
            assert_eq!(values(&rows), [73, 87]);
            cap.parked_bytes = e.usage().parked_bytes;
        }
        let e = engine(dir.path(), cap);
        let forward = Arc::new(Forward {
            engine: e.clone(),
            observed: Mutex::new(None),
            pause: false,
        });
        let service = ServiceAdapter::new(
            forward.clone(),
            e.clone(),
            Box::new(move |_| Ok(translation(&path, true))),
        );
        service.set_lake_enabled(true);
        assert_ne!(service.exec(&params(43)).status_code, 0);
        assert_eq!(
            forward
                .observed
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .terminal(),
            Some(Ok(()))
        );
        let id = InstanceId { hi: 6, lo: 43 };
        assert!(matches!(
            service.disposition(&id),
            Some(Completion::AcceptedFailure(LakeOutcome {
                class: LakeClassKind::Failed,
                reason: ReasonCode::Cn(CnReason::PROCESS_LIMIT),
                phase: 4
            }))
        ));
        let (fetch, bytes) = service.fetch(&id);
        assert_ne!(fetch.status.status_code, 0);
        assert!(bytes.is_empty());
        zero(&e);
    }

    #[test]
    fn external_observer_gets_ticket_and_bound_owner_before_prepare() {
        type Notice = (bool, AttemptId, InstanceId, Option<Arc<StoreSetHandle>>);
        struct Observe {
            events: mpsc::Sender<Notice>,
            resume: Mutex<mpsc::Receiver<()>>,
        }
        impl SubmissionObserver for Observe {
            fn admitted(&self, a: &AttemptId, i: &InstanceId) {
                self.events.send((false, *a, *i, None)).unwrap();
            }
            fn accepted(&self, a: &AttemptId, i: &InstanceId, set: Option<&Arc<StoreSetHandle>>) {
                self.events.send((true, *a, *i, set.cloned())).unwrap();
                self.resume
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap();
            }
        }
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let e = engine(dir.path(), limits());
        let path = parquet(dir.path(), "a");
        let mut s = submission(44, Arc::new(translation(&path, true)));
        let set = StoreSetHandle::checked(&[StoreProperties::new(
            "http://localhost:9000",
            "region",
            "access",
            "secret",
            "s3://fixture/prefix/",
        )])
        .unwrap();
        s.stores = Some(set.clone());
        let (a, i) = (s.attempt, s.instance);
        let w = witness(&e, &a);
        w.hold_before(Stage::BuildCommitted);
        let _release = Release(&w);
        let (events, rx) = mpsc::channel();
        let (resume, gate) = mpsc::channel();
        let worker = e.clone();
        let handle = thread::spawn(move || {
            worker.submit_observed(
                s,
                Arc::new(Observe {
                    events,
                    resume: Mutex::new(gate),
                }),
            )
        });
        let (accepted, actual_a, actual_i, _) = rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!((accepted, actual_a, actual_i), (false, a, i));
        assert_eq!(e.usage().submissions, 1);
        w.release();
        let (accepted, actual_a, actual_i, bound) =
            rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!((accepted, actual_a, actual_i), (true, a, i));
        assert!(Arc::ptr_eq(&bound.unwrap(), &set));
        assert!(w.stage().unwrap() < Stage::Prepared);
        resume.send(()).unwrap();
        done(handle.join().unwrap());
        zero(&e);
    }

    #[test]
    fn takeover_between_ordinary_and_declared_results_uses_the_current_dispatch() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let ordinary = parquet_rows(dir.path(), "a", vec![901]);
        let lake = parquet(other.path(), "a");
        let e = engine(dir.path(), limits());
        let service = ServiceAdapter::new(
            e.clone(),
            e.clone(),
            Box::new(move |p| match p.params.as_ref().unwrap().query_id.lo {
                1 => Ok(translation(&lake, true)),
                2 => Ok(translation(&ordinary, false)),
                _ => {
                    let mut bad = translation(&ordinary, false);
                    bad.plan = Plan::default();
                    Ok(bad)
                }
            }),
        );
        service.set_lake_enabled(true);
        let run = |qid| {
            let mut p = params(45);
            p.params.as_mut().unwrap().query_id.lo = qid;
            service.exec(&p)
        };
        assert_eq!(run(2).status_code, 0);
        assert_eq!(run(1).status_code, 0);
        attachment(&service, 45);
        assert_eq!(run(1).status_code, 0);
        assert_eq!(run(2).status_code, 0);
        assert_attachment(&service, 45, &["901"]);
        zero(&e);
        assert_eq!(run(1).status_code, 0);
        assert_ne!(run(3).status_code, 0);
        let (reply, bytes) = service.fetch(&InstanceId { hi: 6, lo: 45 });
        assert!(bytes.is_empty(), "failed takeover delivered older rows");
        assert_ne!(reply.status.status_code, 0);
        assert_eq!(run(2).status_code, 0);
        assert_ne!(run(3).status_code, 0);
        let (reply, bytes) = service.fetch(&InstanceId { hi: 6, lo: 45 });
        assert_eq!(
            reply.status.status_code,
            starrocks_thrift::status_code::TStatusCode::INTERNAL_ERROR.0
        );
        assert!(
            reply
                .status
                .error_msgs
                .join(" ")
                .contains("no buffered result")
        );
        assert!(bytes.is_empty());
        zero(&e);
    }

    #[test]
    fn independently_supplied_store_counts_towards_the_submission_budget() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let cap = QueueLimits {
            submission_bytes: 64 << 10,
            ..limits()
        };
        let e = engine(dir.path(), cap);
        let path = parquet(dir.path(), "a");
        let plan = Arc::new(translation(&path, true));
        done(e.submit(submission(46, plan.clone())));
        let mut s = submission(47, plan);
        s.stores = Some(
            StoreSetHandle::checked(&[StoreProperties::new(
                "http://localhost:9000",
                "region",
                "access",
                &"x".repeat(128 << 10),
                "s3://fixture/prefix/",
            )])
            .unwrap(),
        );
        let w = witness(&e, &s.attempt);
        assert!(matches!(
            e.submit(s),
            Completion::Refused(LakeOutcome {
                class: LakeClassKind::Failed,
                reason: ReasonCode::Cn(CnReason::PROCESS_LIMIT),
                phase: 1
            })
        ));
        assert_eq!(w.stage(), None);
        zero(&e);
    }

    fn load_p7_count_pair() -> (
        TExecPlanFragmentParams,
        TExecPlanFragmentParams,
        AssignmentReceipt,
    ) {
        let base = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("crates/starrocks-plan-translator/tests/fixtures/lake");
        let decode = |file: &str| {
            let bytes = fs::read(base.join(file)).unwrap();
            TExecPlanFragmentParams::read_from_in_protocol(&mut TBinaryInputProtocol::new(
                bytes.as_slice(),
                true,
            ))
            .unwrap()
        };
        let root = decode("P7-count-pilot-default-0.bin");
        let sender = decode("P7-count-pilot-default-1.bin");
        let receipt = AssignmentReceipt::from_manifest(
            &fs::read_to_string(base.join("receipts/P7-count-pilot-default.json")).unwrap(),
        )
        .unwrap();
        (root, sender, receipt)
    }

    #[test]
    fn c6_raw_root_linked_preflight() {
        use sirius_starrocks_cn::{EngineSteps, StepExecutor};

        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let e = engine(dir.path(), limits());
        let steps = EngineSteps::new(e.clone());
        let (root, _sender, receipt) = load_p7_count_pair();

        let project_expr = &root
            .fragment
            .as_ref()
            .unwrap()
            .plan
            .as_ref()
            .unwrap()
            .nodes
            .iter()
            .find(|n| n.node_id == 4)
            .unwrap()
            .project_node
            .as_ref()
            .unwrap()
            .slot_map
            .as_ref()
            .unwrap()[&4]
            .nodes[0];
        let fn_call = project_expr.fn_.as_ref().unwrap();
        let arg_prims: Vec<_> = fn_call
            .arg_types
            .iter()
            .map(|t| {
                t.types.as_ref().unwrap()[0]
                    .scalar_type
                    .as_ref()
                    .unwrap()
                    .type_
            })
            .collect();
        let ret_prim = fn_call.ret_type.types.as_ref().unwrap()[0]
            .scalar_type
            .as_ref()
            .unwrap()
            .type_;
        let expr_prim = project_expr.type_.types.as_ref().unwrap()[0]
            .scalar_type
            .as_ref()
            .unwrap()
            .type_;
        println!(
            "C6_RAW_ROOT_OPERATOR name={} fid={:?} arity={} arg_types={arg_prims:?} ret_type={ret_prim:?} expr_type={expr_prim:?}",
            fn_call.name.function_name, fn_call.fid, project_expr.num_children
        );

        let inputs = [ExchangeInput {
            node_id: 2,
            stream_view: "sirius_stream_2".to_string(),
            names: vec!["c0".to_string()],
        }];
        let host = HostConfig {
            authorized_prefixes: vec!["s3://fixture-bucket-1/".to_string()],
        };
        let build_entered = std::sync::atomic::AtomicBool::new(false);
        let plan = match PlanTranslator::new().translate_fragment_with_exchange_inputs_and_receipt(
            &root,
            &inputs,
            &host,
            &receipt.attempt,
            Some(&receipt),
        ) {
            Ok(plan) => plan,
            Err(err) => {
                let entered = build_entered.load(std::sync::atomic::Ordering::SeqCst);
                println!(
                    "C6_RAW_ROOT_PREFLIGHT stage=translate build_entered={entered} error={err}"
                );
                println!("C6_RAW_ROOT_PREFLIGHT_DEBUG error_debug={err:?}");
                zero(&e);
                panic!(
                    "raw P7-count root failed before build (stage=translate, build_entered={entered}): {err}"
                );
            }
        };

        build_entered.store(true, std::sync::atomic::Ordering::SeqCst);
        let entered = build_entered.load(std::sync::atomic::Ordering::SeqCst);
        let exec = root.params.as_ref().unwrap();
        let built = match steps.build(Submission {
            attempt: AttemptId {
                query_hi: receipt.attempt.query_hi,
                query_lo: receipt.attempt.query_lo,
                epoch: receipt.attempt.epoch,
            },
            instance: InstanceId {
                hi: exec.fragment_instance_id.hi,
                lo: exec.fragment_instance_id.lo,
            },
            plan: Arc::new(plan),
            stores: None,
        }) {
            Ok(built) => built,
            Err(outcome) => {
                println!(
                    "C6_RAW_ROOT_PREFLIGHT stage=build build_entered={entered} outcome={outcome:?}"
                );
                zero(&e);
                panic!("raw P7-count root failed at EngineSteps::build: {outcome:?}");
            }
        };
        println!("C6_RAW_ROOT_PREFLIGHT stage=build_ok build_entered={entered}");
        assert_eq!(e.usage().built_unrun, 1);
        steps.release(built);
        zero(&e);
    }

    struct LoopbackStore {
        endpoint: String,
        runtime: Option<tokio::runtime::Runtime>,
    }

    impl LoopbackStore {
        fn start(objects: std::collections::HashMap<String, Vec<u8>>) -> Self {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            use tokio::net::TcpSocket;

            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .unwrap();
            let objects = Arc::new(objects);
            let port = runtime.block_on(async {
                let socket = TcpSocket::new_v4().unwrap();
                socket.set_reuseaddr(true).unwrap();
                socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
                let listener = socket.listen(4096).unwrap();
                let port = listener.local_addr().unwrap().port();
                let objects = objects.clone();
                tokio::spawn(async move {
                    while let Ok((mut stream, _)) = listener.accept().await {
                        let objects = objects.clone();
                        tokio::spawn(async move {
                            let mut buf = Vec::with_capacity(1024);
                            let mut tmp = [0_u8; 1024];
                            loop {
                                let header_end = loop {
                                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                                    {
                                        break Some(pos);
                                    }
                                    match stream.read(&mut tmp).await {
                                        Ok(0) | Err(_) => break None,
                                        Ok(n) => buf.extend_from_slice(&tmp[..n]),
                                    }
                                };
                                let Some(pos) = header_end else {
                                    break;
                                };
                                let head = String::from_utf8_lossy(&buf[..pos]).into_owned();
                                buf.drain(..pos + 4);
                                let mut lines = head.split("\r\n");
                                let Some(req_line) = lines.next() else {
                                    break;
                                };
                                let mut parts = req_line.split_whitespace();
                                let method = parts.next().unwrap_or("");
                                let target = parts.next().unwrap_or("");
                                let mut range_hdr: Option<String> = None;
                                for line in lines {
                                    if let Some((k, v)) = line.split_once(':')
                                        && k.trim().eq_ignore_ascii_case("range")
                                    {
                                        range_hdr = Some(v.trim().to_string());
                                    }
                                }
                                if target.contains("list-type=2") {
                                    let xml = b"<?xml version=\"1.0\" encoding=\"UTF-8\"?><ListBucketResult></ListBucketResult>";
                                    let resp = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                                        xml.len()
                                    );
                                    if stream.write_all(resp.as_bytes()).await.is_err()
                                        || stream.write_all(xml).await.is_err()
                                    {
                                        break;
                                    }
                                    continue;
                                }
                                let path = target.split('?').next().unwrap_or("");
                                let Some(data) = objects.get(path) else {
                                    let _ = stream
                                        .write_all(
                                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                                        )
                                        .await;
                                    continue;
                                };
                                let mut lo = 0_usize;
                                let mut hi = data.len() - 1;
                                let mut partial = false;
                                if let Some(rng) = range_hdr.as_deref()
                                    && let Some(bounds) = rng.strip_prefix("bytes=")
                                    && let Some((a, b)) = bounds.split_once('-')
                                {
                                    partial = true;
                                    if a.is_empty() {
                                        let suffix: usize = b.parse().unwrap_or(0);
                                        lo = data.len().saturating_sub(suffix);
                                    } else {
                                        lo = a.parse().unwrap_or(0);
                                        if !b.is_empty() {
                                            hi = b.parse::<usize>().unwrap_or(hi).min(hi);
                                        }
                                    }
                                }
                                if lo > hi || hi >= data.len() {
                                    let _ = stream
                                        .write_all(
                                            b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                                        )
                                        .await;
                                    continue;
                                }
                                let len = hi - lo + 1;
                                let status = if partial {
                                    "206 Partial Content"
                                } else {
                                    "200 OK"
                                };
                                let range_line = if partial {
                                    format!("Content-Range: bytes {lo}-{hi}/{}\r\n", data.len())
                                } else {
                                    String::new()
                                };
                                let resp = format!(
                                    "HTTP/1.1 {status}\r\nAccept-Ranges: bytes\r\nETag: \"c6-etag\"\r\n{range_line}Content-Length: {len}\r\nConnection: keep-alive\r\n\r\n"
                                );
                                if stream.write_all(resp.as_bytes()).await.is_err() {
                                    break;
                                }
                                if method != "HEAD"
                                    && stream.write_all(&data[lo..=hi]).await.is_err()
                                {
                                    break;
                                }
                            }
                        });
                    }
                });
                port
            });
            Self {
                endpoint: format!("http://127.0.0.1:{port}"),
                runtime: Some(runtime),
            }
        }
    }

    impl Drop for LoopbackStore {
        fn drop(&mut self) {
            if let Some(rt) = self.runtime.take() {
                rt.shutdown_background();
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct ObservedBatch {
        cols: usize,
        dt: DataType,
        values: Vec<Option<i64>>,
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    struct ObservedTrace {
        builds_root: Vec<Result<(), LakeOutcome>>,
        builds_sender: Vec<Result<(), LakeOutcome>>,
        runs_sender: Vec<Result<(), LakeOutcome>>,
        runs_root: Vec<Result<(), LakeOutcome>>,
        relays: Vec<Result<usize, LakeOutcome>>,
        takes: Vec<Result<usize, LakeOutcome>>,
    }

    #[derive(Clone, Debug)]
    struct ObservedSteps {
        inner: Arc<sirius_starrocks_cn::EngineSteps>,
        trace: Arc<Mutex<ObservedTrace>>,
        observed_arrow: Arc<Mutex<Vec<ObservedBatch>>>,
    }

    struct ObservedBuilt {
        inner: sirius_starrocks_cn::EngineBuilt,
        producer: bool,
    }

    impl ObservedSteps {
        fn new(e: Arc<SiriusEngine>) -> Self {
            Self {
                inner: Arc::new(sirius_starrocks_cn::EngineSteps::new(e)),
                trace: Arc::default(),
                observed_arrow: Arc::default(),
            }
        }
    }

    impl sirius_starrocks_cn::StepExecutor for ObservedSteps {
        type Built = ObservedBuilt;

        fn build(&self, s: Submission) -> Result<ObservedBuilt, LakeOutcome> {
            let producer = !s.plan.lake_scans.is_empty();
            let res = self.inner.build(s);
            let outcome = res.as_ref().map(|_| ()).map_err(|&err| err);
            {
                let mut trace = self.trace.lock().unwrap();
                if producer {
                    trace.builds_sender.push(outcome);
                } else {
                    trace.builds_root.push(outcome);
                }
            }
            res.map(|inner| ObservedBuilt { inner, producer })
        }

        fn prepare(&self, b: &ObservedBuilt) -> Result<(), LakeOutcome> {
            self.inner.prepare(&b.inner)
        }

        fn run(&self, b: &ObservedBuilt) -> Result<(), LakeOutcome> {
            let res = self.inner.run(&b.inner);
            {
                let mut trace = self.trace.lock().unwrap();
                if b.producer {
                    trace.runs_sender.push(res);
                } else {
                    trace.runs_root.push(res);
                }
            }
            res
        }

        fn relay(
            &self,
            from: &ObservedBuilt,
            source_stream_id: u64,
            to: &ObservedBuilt,
            input_stream_id: u64,
            sender_id: u32,
        ) -> Result<usize, LakeOutcome> {
            let res = self.inner.relay(
                &from.inner,
                source_stream_id,
                &to.inner,
                input_stream_id,
                sender_id,
            );
            self.trace.lock().unwrap().relays.push(res);
            res
        }

        fn take_result(&self, b: &ObservedBuilt) -> Result<FragmentResult, LakeOutcome> {
            use arrow_array::Array;
            let res = self.inner.take_result(&b.inner);
            self.trace
                .lock()
                .unwrap()
                .takes
                .push(res.as_ref().map(|r| r.batches().len()).map_err(|&err| err));
            let result = res?;
            for batch in result.batches() {
                if batch.num_rows() == 0 {
                    continue;
                }
                let ncols = batch.num_columns();
                let dt = batch.schema().field(0).data_type().clone();
                let vals = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .map(|arr| {
                        (0..arr.len())
                            .map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
                            .collect()
                    })
                    .unwrap_or_default();
                self.observed_arrow.lock().unwrap().push(ObservedBatch {
                    cols: ncols,
                    dt,
                    values: vals,
                });
            }
            Ok(result)
        }

        fn release(&self, b: ObservedBuilt) {
            self.inner.release(b.inner);
        }
    }

    #[test]
    fn c6_linked_value_controls() {
        use sirius_starrocks_cn::{
            ControllerLimits, FetchReply, LakeHost, QueryController, ReceiptSource, SystemClock,
        };

        struct SingleReceipt(Arc<AssignmentReceipt>);
        impl ReceiptSource for SingleReceipt {
            fn receipt_for(
                &self,
                a: &AttemptId,
                _: &TExecPlanFragmentParams,
            ) -> Option<Arc<AssignmentReceipt>> {
                (a.epoch == self.0.attempt.epoch).then(|| self.0.clone())
            }
        }

        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let e = engine(dir.path(), limits());

        let write_nullable_i64 = |name: &str, rows: Vec<Option<i64>>| -> Vec<u8> {
            let file = dir.path().join(format!("{name}.parquet"));
            let values: ArrayRef = Arc::new(Int64Array::from(rows));
            let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
            let batch = RecordBatch::try_new(schema.clone(), vec![values]).unwrap();
            let mut writer =
                ArrowWriter::try_new(fs::File::create(&file).unwrap(), schema, None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
            fs::read(&file).unwrap()
        };

        let mut objects = std::collections::HashMap::new();
        objects.insert(
            "/fixture-bucket-1/plain/two_four.parquet".to_string(),
            write_nullable_i64("two_four", vec![Some(2), Some(4)]),
        );
        objects.insert(
            "/fixture-bucket-1/plain/all_null.parquet".to_string(),
            write_nullable_i64("all_null", vec![None, None]),
        );
        objects.insert(
            "/fixture-bucket-1/plain/max_zero.parquet".to_string(),
            write_nullable_i64("max_zero", vec![Some(i64::MAX), Some(0)]),
        );
        objects.insert(
            "/fixture-bucket-1/plain/overflow.parquet".to_string(),
            write_nullable_i64("overflow", vec![Some(i64::MAX), Some(1)]),
        );
        let store = LoopbackStore::start(objects.clone());

        let (raw_root, raw_sender, raw_receipt) = load_p7_count_pair();
        let root_exec = raw_root.params.as_ref().unwrap();
        let root_id = InstanceId {
            hi: root_exec.fragment_instance_id.hi,
            lo: root_exec.fragment_instance_id.lo,
        };

        let cells: serde_json::Value = serde_json::from_str(include_str!(
            "../crates/starrocks-plan-translator/tests/fixtures/lake/assignments.json"
        ))
        .unwrap();
        let hex = cells["P1-default"]["wire"][1].as_str().unwrap();
        let (pairs, tail) = hex.as_bytes().as_chunks::<2>();
        assert!(tail.is_empty());
        let sender_bytes: Vec<u8> = pairs
            .iter()
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
            .collect();
        let sender_template = TExecPlanFragmentParams::read_from_in_protocol(
            &mut TBinaryInputProtocol::new(sender_bytes.as_slice(), true),
        )
        .unwrap();

        let make_bigint_sender =
            |key: Option<&str>| -> (TExecPlanFragmentParams, AssignmentReceipt) {
                let mut sender = sender_template.clone();
                let slots = sender
                    .desc_tbl
                    .as_mut()
                    .unwrap()
                    .slot_descriptors
                    .as_mut()
                    .unwrap();
                slots.retain(|s| s.col_name.as_deref() == Some("id"));
                assert_eq!(slots.len(), 1);
                let tuple_id = slots[0].parent.unwrap();
                let slot_id = slots[0].id.unwrap();
                let slot_ty = slots[0].slot_type.clone().unwrap();

                let mut proj_expr = raw_root
                    .fragment
                    .as_ref()
                    .unwrap()
                    .output_exprs
                    .as_ref()
                    .unwrap()[0]
                    .clone();
                proj_expr.nodes[0].type_ = slot_ty;
                let sr = proj_expr.nodes[0].slot_ref.as_mut().unwrap();
                sr.tuple_id = tuple_id;
                sr.slot_id = slot_id;
                let frag = sender.fragment.as_mut().unwrap();
                frag.output_exprs = Some(vec![proj_expr]);
                frag.output_sink
                    .as_mut()
                    .unwrap()
                    .stream_sink
                    .as_mut()
                    .unwrap()
                    .dest_node_id = 2;

                for node in &mut frag.plan.as_mut().unwrap().nodes {
                    if let Some(hdfs) = node.hdfs_scan_node.as_mut() {
                        let props = hdfs
                            .cloud_configuration
                            .as_mut()
                            .unwrap()
                            .cloud_properties
                            .as_mut()
                            .unwrap();
                        props.insert("aws.s3.endpoint".to_string(), store.endpoint.clone());
                        props.insert("aws.s3.enable_ssl".to_string(), "false".to_string());
                    }
                }

                let root_member = raw_receipt
                    .members
                    .iter()
                    .find(|m| m.role == MemberRole::Root)
                    .unwrap();
                let sender_member = raw_receipt
                    .members
                    .iter()
                    .find(|m| m.role == MemberRole::Sender)
                    .unwrap();
                let ex = sender.params.as_mut().unwrap();
                ex.query_id =
                    TUniqueId::new(raw_receipt.attempt.query_hi, raw_receipt.attempt.query_lo);
                ex.fragment_instance_id =
                    TUniqueId::new(sender_member.instance.0, sender_member.instance.1);
                ex.destinations.as_mut().unwrap()[0].fragment_instance_id =
                    TUniqueId::new(root_member.instance.0, root_member.instance.1);
                ex.node_to_per_driver_seq_scan_ranges = None;

                let mut receipt = raw_receipt.clone();
                match key {
                    Some(k) => {
                        let size = objects[k].len() as u64;
                        let uri =
                            format!("s3://fixture-bucket-1{}", &k["/fixture-bucket-1".len()..]);
                        let range = ex
                            .per_node_scan_ranges
                            .get_mut(&0)
                            .unwrap()
                            .first_mut()
                            .unwrap()
                            .scan_range
                            .hdfs_scan_range
                            .as_mut()
                            .unwrap();
                        range.full_path = Some(uri.clone());
                        range.offset = Some(0);
                        range.length = Some(size as i64);
                        range.file_length = Some(size as i64);
                        receipt.scans[0].ranges = vec![RangeEvidence {
                            location: uri.clone(),
                            offset: 0,
                            length: size as i64,
                        }];
                        receipt.scans[0].source = ScanSource::PlainFiles {
                            immutable: true,
                            inventory: vec![FileEvidence {
                                location: uri,
                                size,
                                strong_etag: None,
                            }],
                            exact_names: vec!["id".to_string()],
                        };
                    }
                    None => {
                        ex.per_node_scan_ranges.clear();
                        receipt.scans[0].ranges = vec![];
                        receipt.scans[0].source = ScanSource::PlainFiles {
                            immutable: true,
                            inventory: vec![],
                            exact_names: vec!["id".to_string()],
                        };
                    }
                }
                (sender, receipt)
            };

        let make_group = |receipt: AssignmentReceipt| {
            let steps = ObservedSteps::new(e.clone());
            let here = receipt.members[0].address;
            let epoch = receipt.attempt.epoch;
            let source: Arc<dyn ReceiptSource> = Arc::new(SingleReceipt(Arc::new(receipt)));
            let host_cfg = HostConfig {
                authorized_prefixes: vec!["s3://fixture-bucket-1/".to_string()],
            };
            let host = LakeHost {
                config: host_cfg.clone(),
                epoch,
                receipts: Some(source.clone()),
            };
            let controller = QueryController::new(
                steps.clone(),
                SystemClock,
                source,
                ControllerLimits::default(),
                here,
            )
            .with_host(host_cfg, epoch);
            let svc =
                ServiceAdapter::with_controller(e.clone(), e.clone(), host, controller.clone());
            (svc, controller, steps)
        };

        // Value & Arrow-type + MySQL-wire controls: [2,4] -> 6, [NULL,NULL] -> 0, [] -> 0, [i64::MAX,0] -> i64::MAX.
        for (key, expected_val, expected_text, require_nonempty_relay) in [
            (
                Some("/fixture-bucket-1/plain/two_four.parquet"),
                6_i64,
                "6",
                true,
            ),
            (
                Some("/fixture-bucket-1/plain/all_null.parquet"),
                0_i64,
                "0",
                true,
            ),
            (None, 0_i64, "0", false),
            (
                Some("/fixture-bucket-1/plain/max_zero.parquet"),
                i64::MAX,
                "9223372036854775807",
                true,
            ),
        ] {
            let (sender, receipt) = make_bigint_sender(key);
            let (svc, controller, steps) = make_group(receipt);
            let r_status = svc.exec(&raw_root);
            assert_eq!(r_status.status_code, 0, "{:?}", r_status.error_msgs);
            let s_status = svc.exec(&sender);
            assert_eq!(s_status.status_code, 0, "{:?}", s_status.error_msgs);

            let trace = steps.trace.lock().unwrap().clone();
            assert_eq!(trace.builds_root, vec![Ok(())]);
            assert_eq!(trace.builds_sender, vec![Ok(())]);
            assert_eq!(trace.runs_sender, vec![Ok(())]);
            assert_eq!(trace.runs_root, vec![Ok(())]);
            let [Ok(moved)] = trace.relays.as_slice() else {
                panic!(
                    "expected one successful relay for {key:?}, got {:?}",
                    trace.relays
                );
            };
            if require_nonempty_relay {
                assert!(
                    *moved > 0,
                    "expected nonempty relay for {key:?}, got {moved}"
                );
            }
            assert_eq!(trace.takes.len(), 1);
            assert!(trace.takes[0].is_ok());
            if key == Some("/fixture-bucket-1/plain/max_zero.parquet") {
                println!(
                    "C6OV_BOUNDARY_OK case=max_zero moved_batches={moved} trace={trace:?} expected={expected_text}"
                );
            }

            assert_eq!(
                *steps.observed_arrow.lock().unwrap(),
                vec![ObservedBatch {
                    cols: 1,
                    dt: DataType::Int64,
                    values: vec![Some(expected_val)],
                }],
                "Arrow FragmentResult must be 1 Int64 column with exact value for {key:?}"
            );

            let (wire, attachment) = svc.fetch(&root_id);
            assert_eq!(wire.status.status_code, 0, "{:?}", wire.status.error_msgs);
            let batch = TResultBatch::read_from_in_protocol(&mut TBinaryInputProtocol::new(
                attachment.as_slice(),
                true,
            ))
            .unwrap();
            assert_eq!(batch.rows.len(), 1);
            let row = &batch.rows[0];
            assert_ne!(row[0], 0xFB, "expected non-NULL MySQL cell");
            assert_eq!(row[0] as usize, row.len() - 1);
            assert_eq!(std::str::from_utf8(&row[1..]).unwrap(), expected_text);

            let (end, rest) = svc.fetch(&root_id);
            assert_eq!(end.status.status_code, 0);
            assert_eq!(end.eos, Some(true));
            assert!(rest.is_empty());
            assert_eq!(controller.usage().parked_owners, 0);
            drop((svc, controller, steps));
            zero(&e);
        }

        // Overflow control: [i64::MAX, 1] must succeed through sender build/run and nonempty relay,
        // then fail in the real root EngineSteps::run with no take_result or rows.
        {
            let (sender, receipt) =
                make_bigint_sender(Some("/fixture-bucket-1/plain/overflow.parquet"));
            let (svc, controller, steps) = make_group(receipt);
            let r_status = svc.exec(&raw_root);
            assert_eq!(r_status.status_code, 0, "{:?}", r_status.error_msgs);
            assert_eq!(steps.trace.lock().unwrap().builds_root, vec![Ok(())]);
            let s_status = svc.exec(&sender);
            assert_ne!(
                s_status.status_code, 0,
                "HUGEINT->BIGINT overflow must fail rather than wrap or return NULL"
            );

            let trace = steps.trace.lock().unwrap().clone();
            assert_eq!(trace.builds_root, vec![Ok(())]);
            assert_eq!(trace.builds_sender, vec![Ok(())]);
            assert_eq!(trace.runs_sender, vec![Ok(())]);
            let [Ok(moved)] = trace.relays.as_slice() else {
                panic!(
                    "expected one successful relay before overflow, got {:?}",
                    trace.relays
                );
            };
            assert!(
                *moved > 0,
                "expected nonempty relay before overflow, got {moved}"
            );
            let [Err(root_err)] = trace.runs_root.as_slice() else {
                panic!(
                    "expected real root EngineSteps::run to return Err on overflow, got {:?}",
                    trace.runs_root
                );
            };
            assert!(
                matches!(root_err.class, LakeClassKind::Failed),
                "unexpected overflow class: {root_err:?}"
            );
            assert!(
                matches!(root_err.reason, ReasonCode::Engine(_)),
                "unexpected overflow reason domain: {root_err:?}"
            );
            assert_eq!(root_err.phase, 4);
            assert!(
                trace.takes.is_empty(),
                "take_result must not be called after failed root run: {:?}",
                trace.takes
            );

            let (wire, attachment) = svc.fetch(&root_id);
            assert_ne!(wire.status.status_code, 0);
            assert!(attachment.is_empty(), "overflow leaked result rows");
            let Some(Completion::AcceptedFailure(disp)) = svc.disposition(&root_id) else {
                panic!(
                    "expected AcceptedFailure on overflow, got {:?}",
                    svc.disposition(&root_id)
                );
            };
            assert_eq!(
                disp, *root_err,
                "service AcceptedFailure must match real root run error"
            );
            println!(
                "C6OV_BOUNDARY_OVERFLOW case=max_one moved_batches={moved} root_err={root_err:?} sender_status={} sender_msgs={:?} fetch_status={} fetch_msgs={:?}",
                s_status.status_code,
                s_status.error_msgs,
                wire.status.status_code,
                wire.status.error_msgs
            );
            assert!(steps.observed_arrow.lock().unwrap().is_empty());
            assert_eq!(controller.usage().parked_owners, 0);
            drop((svc, controller, steps));
            zero(&e);
        }

        // Genuine unmodified P7-count pair in both arrival orders: always cn_lake_unsupported_scan, no root run/relay/rows.
        {
            let (svc, controller, steps) = make_group(raw_receipt.clone());
            let r_status = svc.exec(&raw_root);
            assert_eq!(r_status.status_code, 0, "{:?}", r_status.error_msgs);
            assert_eq!(steps.trace.lock().unwrap().builds_root, vec![Ok(())]);
            let s_status = svc.exec(&raw_sender);
            assert_ne!(s_status.status_code, 0);
            assert!(
                s_status
                    .error_msgs
                    .join(" ")
                    .contains("cn_lake_unsupported_scan"),
                "{:?}",
                s_status.error_msgs
            );
            let (wire, attachment) = svc.fetch(&root_id);
            assert_ne!(wire.status.status_code, 0);
            assert!(attachment.is_empty());
            assert!(
                wire.status.error_msgs.join(" ").contains(
                    "declared scan failed: unsupported, cn_lake_unsupported_scan, phase 2"
                ),
                "{:?}",
                wire.status.error_msgs
            );
            let trace = steps.trace.lock().unwrap().clone();
            assert!(trace.builds_sender.is_empty());
            assert!(trace.runs_root.is_empty());
            assert!(trace.relays.is_empty());
            assert!(trace.takes.is_empty());
            assert_eq!(controller.usage().parked_owners, 0);
            drop((svc, controller, steps));
            zero(&e);
        }
        {
            let (svc, controller, steps) = make_group(raw_receipt.clone());
            let s_status = svc.exec(&raw_sender);
            assert_ne!(s_status.status_code, 0);
            assert!(
                s_status
                    .error_msgs
                    .join(" ")
                    .contains("cn_lake_unsupported_scan"),
                "{:?}",
                s_status.error_msgs
            );
            assert!(steps.trace.lock().unwrap().builds_root.is_empty());
            let attempt = AttemptId {
                query_hi: raw_receipt.attempt.query_hi,
                query_lo: raw_receipt.attempt.query_lo,
                epoch: raw_receipt.attempt.epoch,
            };
            assert!(matches!(
                controller.fetch(attempt, root_id),
                FetchReply::Failed(o)
                    if o.reason == ReasonCode::Cn(CnReason::UNSUPPORTED_SCAN) && o.phase == 2
            ));
            let r_status = svc.exec(&raw_root);
            assert_ne!(r_status.status_code, 0);
            assert!(
                r_status.error_msgs.join(" ").contains(
                    "declared scan refused: unsupported, cn_lake_unsupported_scan, phase 2"
                ),
                "{:?}",
                r_status.error_msgs
            );
            let trace = steps.trace.lock().unwrap().clone();
            assert!(trace.builds_root.is_empty());
            assert!(trace.builds_sender.is_empty());
            assert!(trace.runs_root.is_empty());
            assert!(trace.relays.is_empty());
            assert!(trace.takes.is_empty());
            drop((svc, controller, steps));
            zero(&e);
        }
    }
}
