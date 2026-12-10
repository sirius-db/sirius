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
}
