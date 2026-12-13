// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "testing")]

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
    mpsc,
};
use std::{thread, time::Duration};

use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use sirius_starrocks_cn::{
    Completion, EngineCapability, FragmentExecutor, FragmentResult, InstanceId, QueueUsage,
    StoreSetHandle, Submission, SubmissionObserver, testing::ServiceAdapter,
};
use starrocks_plan_translator::{
    CnReason, LakeClassKind, LakeColumnDecl, LakeMissingKind, LakeOutcome, LakeProfileKind,
    LakeScanDecl, LakeTypeKind, ReasonCode, StoreProperties, TranslateError, TranslatedPlan,
};
use starrocks_thrift::{
    data::TResultBatch,
    internal_service::{TExecBatchPlanFragmentsParams, TExecPlanFragmentParams},
    status_code::TStatusCode,
    types::TUniqueId,
};
use thrift::protocol::{TBinaryInputProtocol, TSerializable};

struct Probe(Option<u32>);
impl EngineCapability for Probe {
    fn lake_abi(&self) -> Option<u32> {
        self.0
    }
}

#[derive(Debug)]
struct Recorder;
impl FragmentExecutor for Recorder {
    fn execute(&self, _: &TranslatedPlan) -> Result<FragmentResult, String> {
        Err("ordinary worker diagnostic".into())
    }
    fn submit(&self, _: Submission) -> Completion {
        Completion::AcceptedFailure(LakeOutcome {
            class: LakeClassKind::Unknown(200),
            reason: ReasonCode::Engine(65000),
            phase: 9,
        })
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

fn translated(lake: bool) -> TranslatedPlan {
    let scans = if lake {
        vec![LakeScanDecl {
            scan_id: 1,
            profile: LakeProfileKind::ParquetFiles,
            columns: vec![LakeColumnDecl {
                name: "a".into(),
                ty: LakeTypeKind::BigInt,
                nullable: true,
                field_id: None,
                missing: LakeMissingKind::Required,
            }],
            delete_files: vec![],
            files: vec![],
        }]
    } else {
        vec![]
    };
    TranslatedPlan {
        plan: Default::default(),
        output_names: vec!["a".into()],
        output_partition_columns: None,
        stream_inputs: vec![],
        lake_scans: scans,
        store_properties: vec![],
        raw_ranges: vec![],
        output_stream: None,
    }
}
fn params() -> TExecPlanFragmentParams {
    let mut p = TExecPlanFragmentParams::read_from_in_protocol(&mut TBinaryInputProtocol::new(
        include_bytes!(
            "../crates/starrocks-plan-translator/tests/fixtures/2cn-files-group-by/gather.bin"
        )
        .as_slice(),
        true,
    ))
    .unwrap();
    let ids = p.params.as_mut().unwrap();
    ids.query_id = TUniqueId::new(4, 12);
    ids.fragment_instance_id = TUniqueId::new(3, 11);
    p
}

#[test]
fn b05_all_three_gates_refuse_before_emission_or_enqueue() {
    let mut reasons = vec![];
    for (abi, on) in [(None, true), (Some(89), true), (Some(1), false)] {
        let service = ServiceAdapter::new(
            Arc::new(Recorder),
            Arc::new(Probe(abi)),
            Box::new(|_| Ok(translated(true))),
        );
        service.set_lake_enabled(on);
        assert_ne!(service.exec(&params()).status_code, 0);
        let Some(Completion::Refused(out)) = service.disposition(&InstanceId { hi: 3, lo: 11 })
        else {
            panic!("pre-submit refusal missing")
        };
        assert!(matches!(out.class, LakeClassKind::Unsupported));
        assert_eq!(out.phase, 1);
        let ReasonCode::Engine(number) = out.reason else {
            panic!("CN renumbered the engine reason")
        };
        reasons.push(number);
        let c = service.counters();
        assert_eq!(
            (c.declarations_emitted, c.enqueued, c.submits, c.executes),
            (0, 0, 0, 0)
        );
    }
    assert_eq!(sirius_starrocks_cn::ENGINE_LAKE_DISABLED, 45);
    assert_eq!(reasons, [sirius_starrocks_cn::ENGINE_LAKE_DISABLED; 3]);
    #[cfg(feature = "sirius-engine")]
    assert!(
        sirius_ffi::lake_compiled_reasons()
            .iter()
            .any(|(id, name, _)| *id == reasons[0] && name == "lake_disabled")
    );
}

#[test]
fn b05_b07_enabled_control_keeps_raw_engine_bytes_separate_from_wire_status() {
    let s = ServiceAdapter::new(
        Arc::new(Recorder),
        Arc::new(Probe(Some(1))),
        Box::new(|_| Ok(translated(true))),
    );
    s.set_lake_enabled(true);
    let reply = s.exec(&params());
    assert_ne!(reply.status_code, 0);
    let id = InstanceId { hi: 3, lo: 11 };
    let _ = s.fetch(&id);
    let Some(Completion::AcceptedFailure(o)) = s.disposition(&id) else {
        panic!("missing disposition")
    };
    assert!(matches!(
        (o.class, o.reason, o.phase),
        (LakeClassKind::Unknown(200), ReasonCode::Engine(65000), 9)
    ));
    let c = s.counters();
    assert_eq!(c.submits, 1);
    assert_eq!(c.executes, 0);
}

#[test]
fn b02_ordinary_dispatch_preserves_the_legacy_worker_error() {
    let s = ServiceAdapter::new(
        Arc::new(Recorder),
        Arc::new(Probe(None)),
        Box::new(|_| Ok(translated(false))),
    );
    let reply = s.exec(&params());
    assert_ne!(reply.status_code, 0);
    assert!(
        reply
            .error_msgs
            .iter()
            .any(|m| m.contains("ordinary worker diagnostic"))
    );
    let c = s.counters();
    assert_eq!(c.executes, 1);
    assert_eq!(c.submits, 0);
}

#[test]
fn fetch_of_a_refused_instance_reports_the_latched_class() {
    let service = ServiceAdapter::new(
        Arc::new(Recorder),
        Arc::new(Probe(None)),
        Box::new(|_| Ok(translated(true))),
    );
    let dispatch = service.exec(&params());
    let (fetch, bytes) = service.fetch(&InstanceId { hi: 3, lo: 11 });
    assert_ne!(dispatch.status_code, 0);
    assert!(bytes.is_empty());
    assert_eq!(fetch.status.status_code, dispatch.status_code);
}

#[test]
fn a_declared_non_root_does_not_acknowledge_work_while_disabled() {
    let service = ServiceAdapter::new(
        Arc::new(Recorder),
        Arc::new(Probe(None)),
        Box::new(|_| Ok(translated(true))),
    );
    let mut input = params();
    input
        .fragment
        .as_mut()
        .unwrap()
        .output_sink
        .as_mut()
        .unwrap()
        .type_ = starrocks_thrift::data_sinks::TDataSinkType::DATA_STREAM_SINK;
    let wire = service.exec(&input);
    assert_ne!(wire.status_code, 0);
    assert!(matches!(
        service.disposition(&InstanceId { hi: 3, lo: 11 }),
        Some(Completion::Refused(LakeOutcome {
            class: LakeClassKind::Unsupported,
            reason: ReasonCode::Engine(45),
            phase: 1
        }))
    ));
}

#[test]
fn enabled_non_root_is_refused_before_submission() {
    let service = ServiceAdapter::new(
        Arc::new(Recorder),
        Arc::new(Probe(Some(1))),
        Box::new(|_| Ok(translated(true))),
    );
    service.set_lake_enabled(true);
    let mut input = params();
    input
        .fragment
        .as_mut()
        .unwrap()
        .output_sink
        .as_mut()
        .unwrap()
        .type_ = starrocks_thrift::data_sinks::TDataSinkType::DATA_STREAM_SINK;
    let reply = service.exec(&input);
    assert_eq!(
        reply.status_code,
        starrocks_thrift::status_code::TStatusCode::NOT_IMPLEMENTED_ERROR.0
    );
    assert!(matches!(
        service.disposition(&InstanceId { hi: 3, lo: 11 }),
        Some(Completion::Refused(LakeOutcome {
            class: LakeClassKind::Unsupported,
            reason: ReasonCode::Cn(CnReason::UNSUPPORTED_TOPOLOGY),
            phase: 2,
        }))
    ));
    assert_eq!(service.counters(), Default::default());
}

#[test]
fn checked_set_rejects_an_invalid_port_in_both_builds() {
    let store = starrocks_plan_translator::StoreProperties::new(
        "http://localhost:65536",
        "region",
        "access",
        "secret",
        "s3://fixture/prefix/",
    );
    assert!(sirius_starrocks_cn::StoreSetHandle::checked(&[store]).is_err());
}

#[test]
fn endpoint_and_scope_table_agrees_across_builds() {
    let origin = "http://localhost";
    let bucket = "s3://b/";
    for (endpoint, prefix, ok) in [
        (origin, "", true),
        (origin, "s3://b/data/", true),
        ("http://localhost:0", bucket, false),
        ("http://localhost:65535", bucket, true),
        ("http://localhost:65536", bucket, false),
        ("http://localhost:port", bucket, false),
        ("http://[::1]:9000", bucket, true),
        ("http://[::1", bucket, false),
        ("https://[2001:db8::1]:443", bucket, true),
        ("http://[beef]:9000", bucket, false),
        ("HTTP://localhost", bucket, false),
        ("http://fixture_host", bucket, false),
        (origin, "s3://b/data", false),
        (origin, "s3://b//", false),
        (origin, "s3://b/../", false),
        (origin, "s3://b/%20/", false),
    ] {
        let store = StoreProperties::new(endpoint, "region", "access", "secret", prefix);
        assert_eq!(
            StoreSetHandle::checked(&[store]).is_ok(),
            ok,
            "{endpoint}, {prefix}"
        );
    }
}

#[test]
fn store_diagnostics_only_use_the_shown_endpoint_and_prefix() {
    for (endpoint, prefix, host, shown_prefix, valid) in [
        (
            "node?next=x://private",
            "bucket/path#x://private",
            "node",
            "bucket/path",
            false,
        ),
        (
            "user:private@node",
            "s3://b/a?private",
            "<redacted>",
            "s3://b/a",
            false,
        ),
        (
            "http://user:p/rivate@node",
            "s3://b/path/",
            "<redacted>",
            "s3://b/path/",
            false,
        ),
        (
            "http://node",
            "s3://b/private@key/",
            "node",
            "<redacted>",
            true,
        ),
    ] {
        let store = StoreProperties::new(endpoint, "region", "key-id", "key-value", prefix);
        let shown = store.redacted();
        assert_eq!(
            (shown.endpoint_host.as_str(), shown.uri_prefix.as_str()),
            (host, shown_prefix)
        );
        let mut reports = vec![
            format!("{store:?}"),
            format!("{:?}", store.factory_settings()),
        ];
        match StoreSetHandle::checked(&[store]) {
            Ok(set) => {
                assert!(valid);
                assert_eq!(set.stores().len(), 1);
                assert_eq!(set.stores()[0].endpoint_host, host);
                assert_eq!(set.stores()[0].uri_prefix, shown_prefix);
                reports.push(format!("{set:?}"));
            }
            Err(message) => {
                assert!(!valid);
                reports.push(message);
            }
        }
        for report in reports {
            for hidden in ["key-id", "key-value", "private", "user:", "rivate@"] {
                assert!(!report.contains(hidden), "{report}");
            }
        }
    }
}

#[test]
fn unwound_dispatch_latches_its_refusal_then_releases_the_instance() {
    #[derive(Debug)]
    struct PanicAt(AtomicUsize);
    impl FragmentExecutor for PanicAt {
        fn execute(&self, _: &TranslatedPlan) -> Result<FragmentResult, String> {
            unreachable!()
        }
        fn usage(&self) -> QueueUsage {
            QueueUsage::default()
        }
        fn submit(&self, _: Submission) -> Completion {
            unreachable!()
        }
        fn submit_observed(&self, s: Submission, obs: Arc<dyn SubmissionObserver>) -> Completion {
            let call = self.0.fetch_add(1, Ordering::Relaxed);
            if call == 0 {
                panic!("fixture: submit unwound before acceptance");
            }
            obs.admitted(&s.attempt, &s.instance);
            obs.accepted(&s.attempt, &s.instance, s.stores.as_ref());
            if call == 1 {
                panic!("fixture: submit unwound after acceptance");
            }
            Completion::Done(FragmentResult::new(vec![]))
        }
    }
    let service = ServiceAdapter::new(
        Arc::new(PanicAt(AtomicUsize::new(0))),
        Arc::new(Probe(Some(1))),
        Box::new(|_| Ok(translated(true))),
    );
    service.set_lake_enabled(true);
    let id = InstanceId { hi: 3, lo: 11 };
    for (phase, what) in [(1, "refused"), (4, "failed")] {
        let reply = service.exec(&params());
        assert_eq!(reply.status_code, TStatusCode::INTERNAL_ERROR.0);
        assert_eq!(
            reply.error_msgs,
            [format!(
                "declared scan {what}: failed, engine reason 33, phase {phase}"
            )]
        );
        let outcome = match (phase, service.disposition(&id)) {
            (1, Some(Completion::Refused(o))) | (4, Some(Completion::AcceptedFailure(o))) => o,
            _ => panic!("wrong post-unwind disposition"),
        };
        assert_eq!(
            outcome,
            LakeOutcome {
                class: LakeClassKind::Failed,
                reason: ReasonCode::Engine(33),
                phase
            }
        );
        let (failed, bytes) = service.fetch(&id);
        assert_eq!(failed.status, reply);
        assert!(bytes.is_empty());
    }
    assert_eq!(service.exec(&params()).status_code, 0);
    let (next, bytes) = service.fetch(&id);
    assert_eq!(next.status.status_code, 0);
    assert!(!bytes.is_empty());
}

#[derive(Debug)]
struct RowExecutor {
    hold_execute: Option<Pause>,
}

fn single_row(value: i64) -> FragmentResult {
    let column = Arc::new(Int64Array::from(vec![value])) as ArrayRef;
    FragmentResult::new(vec![RecordBatch::try_from_iter([("a", column)]).unwrap()])
}

impl FragmentExecutor for RowExecutor {
    fn execute(&self, _: &TranslatedPlan) -> Result<FragmentResult, String> {
        if let Some(pause) = &self.hold_execute {
            pause.wait();
        }
        Ok(single_row(1))
    }
    fn submit(&self, s: Submission) -> Completion {
        Completion::Done(single_row(s.attempt.query_lo))
    }
    fn usage(&self) -> QueueUsage {
        QueueUsage::default()
    }
}

#[test]
fn translation_error_retires_an_unfetched_result() {
    let calls = AtomicUsize::new(0);
    let service = ServiceAdapter::new(
        Arc::new(RowExecutor { hold_execute: None }),
        Arc::new(Probe(Some(1))),
        Box::new(move |_| {
            if calls.fetch_add(1, Ordering::Relaxed) == 0 {
                Ok(translated(true))
            } else {
                Err(TranslateError::MalformedPlan(
                    "fixture translation failed".into(),
                ))
            }
        }),
    );
    service.set_lake_enabled(true);
    assert_eq!(service.exec(&params()).status_code, 0);
    let refused = service.exec(&params());
    assert_eq!(refused.status_code, TStatusCode::INTERNAL_ERROR.0);
    assert!(refused.error_msgs[0].contains("fixture translation failed"));
    let (fetch, bytes) = service.fetch(&InstanceId { hi: 3, lo: 11 });
    assert_eq!(fetch.status.status_code, TStatusCode::INTERNAL_ERROR.0);
    assert!(fetch.status.error_msgs[0].contains("no buffered result"));
    assert!(bytes.is_empty());
}

#[test]
fn a_batch_missing_common_parameters_retires_the_named_disposition() {
    let service = ServiceAdapter::new(
        Arc::new(Recorder),
        Arc::new(Probe(None)),
        Box::new(|_| Ok(translated(true))),
    );
    let id = InstanceId { hi: 3, lo: 11 };
    assert_eq!(
        service.exec(&params()).status_code,
        TStatusCode::NOT_IMPLEMENTED_ERROR.0
    );
    assert!(matches!(
        service.disposition(&id),
        Some(Completion::Refused(_))
    ));
    let batch = TExecBatchPlanFragmentsParams::new(None, Some(vec![params()]));
    let reply = service.exec_batch(&batch);
    assert_eq!(reply.status_code, TStatusCode::INTERNAL_ERROR.0);
    assert!(reply.error_msgs[0].contains("common_param is missing"));
    assert!(
        service.disposition(&id).is_none(),
        "the earlier dispatch still owns the instance"
    );
}

#[derive(Debug)]
struct Pause {
    entered: mpsc::Sender<()>,
    resume: Mutex<mpsc::Receiver<()>>,
}
impl Pause {
    fn wait(&self) {
        self.entered.send(()).unwrap();
        self.resume
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(10))
            .unwrap();
    }
}

#[test]
fn a_declared_dispatch_takes_over_during_translation_or_ordinary_execution() {
    for at_translation in [true, false] {
        let (entered, pending) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let mut pause = Some(Pause {
            entered,
            resume: Mutex::new(resume),
        });
        let hold_execute = if at_translation { None } else { pause.take() };
        let service = Arc::new(ServiceAdapter::new(
            Arc::new(RowExecutor { hold_execute }),
            Arc::new(Probe(Some(1))),
            Box::new(move |p| {
                if p.params.as_ref().unwrap().query_id.lo == 12 {
                    if let Some(pause) = &pause {
                        pause.wait();
                    }
                    Ok(translated(at_translation))
                } else {
                    Ok(translated(true))
                }
            }),
        ));
        service.set_lake_enabled(true);
        let first = Arc::clone(&service);
        let handle = thread::spawn(move || first.exec(&params()));
        pending.recv_timeout(Duration::from_secs(10)).unwrap();
        let id = InstanceId { hi: 3, lo: 11 };
        let (pending, bytes) = service.fetch(&id);
        assert_eq!(pending.status.status_code, TStatusCode::INTERNAL_ERROR.0);
        assert!(pending.status.error_msgs[0].contains("no buffered result"));
        assert!(bytes.is_empty());
        let mut newer = params();
        newer.params.as_mut().unwrap().query_id.lo = 42;
        assert_eq!(service.exec(&newer).status_code, 0);
        release.send(()).unwrap();
        let ended = handle.join().unwrap();
        if at_translation {
            assert_eq!(ended.status_code, TStatusCode::INVALID_ARGUMENT.0);
            assert_eq!(
                ended.error_msgs,
                ["declared scan refused: invalid, cn_lake_duplicate_instance, phase 1"]
            );
        } else {
            assert_eq!(ended.status_code, 0);
        }
        assert_eq!(service.counters().submits, 1);
        let (wire, bytes) = service.fetch(&id);
        assert_eq!(wire.status.status_code, 0);
        let rows = TResultBatch::read_from_in_protocol(&mut TBinaryInputProtocol::new(
            bytes.as_slice(),
            true,
        ))
        .unwrap();
        assert_eq!(rows.rows, [b"\x0242".to_vec()]);
    }
}

#[test]
fn the_checked_set_refuses_conflicting_stores_for_one_prefix() {
    use sirius_starrocks_cn::StoreSetHandle;
    use starrocks_plan_translator::StoreProperties;
    let store = |port| {
        StoreProperties::new(
            &format!("http://localhost:{port}"),
            "region",
            "access",
            "secret",
            "s3://fixture/prefix/",
        )
    };
    assert!(StoreSetHandle::checked(&[store(9000), store(9000)]).is_ok());
    assert!(StoreSetHandle::checked(&[store(9000), store(9001)]).is_err());
}

#[test]
fn a_missing_required_store_field_is_not_an_engine_execution_failure() {
    let service = ServiceAdapter::new(
        Arc::new(Recorder),
        Arc::new(Probe(Some(1))),
        Box::new(|_| {
            let mut p = translated(true);
            p.store_properties
                .push(starrocks_plan_translator::StoreProperties::new(
                    "http://localhost:9000",
                    "",
                    "fixture-access",
                    "fixture-secret",
                    "s3://fixture/prefix/",
                ));
            Ok(p)
        }),
    );
    service.set_lake_enabled(true);
    let wire = service.exec(&params());
    let c = service.counters();
    assert_eq!((c.submits, c.enqueued), (0, 0));
    assert!(
        wire.error_msgs
            .iter()
            .all(|s| !s.contains("fixture-secret"))
    );
    let Some(Completion::Refused(o)) = service.disposition(&InstanceId { hi: 3, lo: 11 }) else {
        panic!("missing refusal")
    };
    assert!(
        matches!((o.class, o.phase), (LakeClassKind::Invalid, 1)),
        "malformed store: {o:?}"
    );
}

#[test]
fn an_unrecognized_cn_reason_is_preserved_internally_but_not_copied_to_the_wire() {
    const UNLISTED: starrocks_plan_translator::CnReason =
        starrocks_plan_translator::CnReason("private fixture label");
    #[derive(Debug)]
    struct Unlisted;
    impl FragmentExecutor for Unlisted {
        fn submit(&self, _: Submission) -> Completion {
            Completion::AcceptedFailure(LakeOutcome {
                class: LakeClassKind::Failed,
                reason: ReasonCode::Cn(UNLISTED),
                phase: 4,
            })
        }
        fn execute(&self, _: &TranslatedPlan) -> Result<FragmentResult, String> {
            panic!("unexpected legacy dispatch")
        }
        fn usage(&self) -> QueueUsage {
            QueueUsage::default()
        }
    }
    let service = ServiceAdapter::new(
        Arc::new(Unlisted),
        Arc::new(Probe(Some(1))),
        Box::new(|_| Ok(translated(true))),
    );
    service.set_lake_enabled(true);
    let wire = service.exec(&params());
    assert!(matches!(
        service.disposition(&InstanceId { hi: 3, lo: 11 }),
        Some(Completion::AcceptedFailure(LakeOutcome {
            reason: ReasonCode::Cn(UNLISTED),
            ..
        }))
    ));
    assert_ne!(wire.status_code, 0);
    assert!(wire.error_msgs.iter().all(|m| !m.contains(UNLISTED.0)));
}
