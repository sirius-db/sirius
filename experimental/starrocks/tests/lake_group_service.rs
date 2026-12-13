// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "testing")]
#[path = "../crates/starrocks-plan-translator/tests/fixtures/lake/fixture.rs"]
mod fixture;
use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use sirius_starrocks_cn::testing::{GroupRootHandoff, ServiceAdapter};
use sirius_starrocks_cn::{
    AttemptId, Completion, ControllerLimits, EngineCapability, FragmentExecutor, FragmentResult,
    InstanceId, LakeHost, QueryController, QueueUsage, ReceiptSource, StepExecutor, Submission,
    SystemClock,
};
use starrocks_plan_translator::{
    AssignmentReceipt, LakeClassKind, LakeOutcome, ReasonCode, StreamInputSchema, TranslatedPlan,
};
use starrocks_thrift::internal_service::TExecPlanFragmentParams;
use std::sync::{Arc, Mutex};

const P1: &str = "P1-default";

#[derive(Debug, Clone, PartialEq, Eq)]
struct BuiltRecord {
    producer: bool,
    bytes: Vec<u8>,
    output_names: Vec<String>,
    stream_inputs: Vec<StreamInputSchema>,
}

#[derive(Debug, Default, Clone)]
struct Steps {
    log: Arc<Mutex<Vec<&'static str>>>,
    built: Arc<Mutex<Vec<BuiltRecord>>>,
    fail_run: Arc<Mutex<Option<LakeOutcome>>>,
}
struct Built {
    producer: bool,
    rows: Mutex<Vec<RecordBatch>>,
}
impl StepExecutor for Steps {
    type Built = Built;
    fn build(&self, s: Submission) -> Result<Built, LakeOutcome> {
        let producer = !s.plan.lake_scans.is_empty();
        self.built.lock().unwrap().push(BuiltRecord {
            producer,
            bytes: s.plan.to_substrait_bytes(),
            output_names: s.plan.output_names.clone(),
            stream_inputs: s.plan.stream_inputs.clone(),
        });
        self.log.lock().unwrap().push("build");
        Ok(Built {
            producer,
            rows: Mutex::new(vec![]),
        })
    }
    fn prepare(&self, _: &Built) -> Result<(), LakeOutcome> {
        Ok(())
    }
    fn run(&self, b: &Built) -> Result<(), LakeOutcome> {
        self.log.lock().unwrap().push(if b.producer {
            "run producer"
        } else {
            "run root"
        });
        if b.producer {
            if let Some(cause) = self.fail_run.lock().unwrap().take() {
                return Err(cause);
            }
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, true),
                Field::new("payload", DataType::Utf8, true),
            ]));
            b.rows.lock().unwrap().push(
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(Int64Array::from(vec![Some(7), None])),
                        Arc::new(StringArray::from(vec![Some("x"), None])),
                    ],
                )
                .unwrap(),
            );
        }
        Ok(())
    }
    fn relay(
        &self,
        a: &Built,
        source: u64,
        b: &Built,
        input: u64,
        sender: u32,
    ) -> Result<usize, LakeOutcome> {
        assert_eq!((source, input, sender), (1, 1, 0));
        self.log.lock().unwrap().push("relay");
        let mut moved = std::mem::take(&mut *a.rows.lock().unwrap());
        let n = moved.len();
        b.rows.lock().unwrap().append(&mut moved);
        Ok(n)
    }
    fn take_result(&self, b: &Built) -> Result<FragmentResult, LakeOutcome> {
        self.log.lock().unwrap().push("take");
        Ok(FragmentResult::new(std::mem::take(
            &mut *b.rows.lock().unwrap(),
        )))
    }
    fn release(&self, _: Built) {
        self.log.lock().unwrap().push("release");
    }
}
#[derive(Debug)]
struct NoExecutor;
impl FragmentExecutor for NoExecutor {
    fn execute(&self, _: &TranslatedPlan) -> Result<FragmentResult, String> {
        panic!("a member of a group was executed as an ordinary plan")
    }
    fn submit(&self, _: Submission) -> Completion {
        panic!("a member of a group was submitted alone")
    }
    fn usage(&self) -> QueueUsage {
        QueueUsage::default()
    }
}
struct Cap;
impl EngineCapability for Cap {
    fn lake_abi(&self) -> Option<u32> {
        Some(1)
    }
}
struct One(Arc<AssignmentReceipt>);
impl ReceiptSource for One {
    fn receipt_for(
        &self,
        a: &AttemptId,
        _: &TExecPlanFragmentParams,
    ) -> Option<Arc<AssignmentReceipt>> {
        (a.epoch == 1).then(|| self.0.clone())
    }
}
fn id(p: &TExecPlanFragmentParams) -> InstanceId {
    let i = &p.params.as_ref().unwrap().fragment_instance_id;
    InstanceId { hi: i.hi, lo: i.lo }
}
fn service(steps: &Steps) -> (ServiceAdapter, QueryController<Steps, SystemClock>) {
    let receipt = Arc::new(fixture::receipt(P1));
    let here = receipt.members[0].address;
    let source: Arc<dyn ReceiptSource> = Arc::new(One(receipt));
    let host = LakeHost {
        config: fixture::host(),
        epoch: 1,
        receipts: Some(source.clone()),
    };
    let controller = QueryController::new(
        steps.clone(),
        SystemClock,
        source,
        ControllerLimits::default(),
        here,
    )
    .with_host(fixture::host(), 1);
    (
        ServiceAdapter::with_controller(
            Arc::new(NoExecutor),
            Arc::new(Cap),
            host,
            controller.clone(),
        ),
        controller,
    )
}

#[test]
fn root_then_sender_and_the_rows_reach_the_fetch_through_the_encoder() {
    for root_first in [true, false] {
        let steps = Steps::default();
        let (svc, controller) = service(&steps);
        let (root, sender) = (fixture::params(P1, 0), fixture::params(P1, 1));
        let order = if root_first {
            [&root, &sender]
        } else {
            [&sender, &root]
        };
        for p in order {
            let status = svc.exec(p);
            assert_eq!(status.status_code, 0, "{:?}", status.error_msgs);
        }
        let (reply, attachment) = svc.fetch(&id(&root));
        println!(
            "GROUP root_first={root_first}: fetch status {} eos {:?} attachment {} bytes; steps {:?}; usage {:?}",
            reply.status.status_code,
            reply.eos,
            attachment.len(),
            steps.log.lock().unwrap(),
            controller.usage()
        );
        assert_eq!(reply.status.status_code, 0);
        assert!(!attachment.is_empty());
        assert_eq!(
            steps
                .log
                .lock()
                .unwrap()
                .iter()
                .filter(|s| **s == "release")
                .count(),
            2
        );
        let usage = controller.usage();
        assert_eq!(
            (usage.live_attempts, usage.parked_owners, usage.credits),
            (0, 0, 0)
        );
    }
}

#[test]
fn a_failure_after_the_root_returned_fails_its_fetch_with_the_cause() {
    let steps = Steps::default();
    let cause = LakeOutcome {
        class: LakeClassKind::Unsupported,
        reason: ReasonCode::Engine(324),
        phase: 4,
    };
    *steps.fail_run.lock().unwrap() = Some(cause);
    let (svc, _controller) = service(&steps);
    let (root, sender) = (fixture::params(P1, 0), fixture::params(P1, 1));
    assert_eq!(svc.exec(&root).status_code, 0);
    let failed = svc.exec(&sender);
    println!(
        "GROUP failure: sender dispatch status {} {:?}",
        failed.status_code, failed.error_msgs
    );
    assert_ne!(failed.status_code, 0);
    let (reply, attachment) = svc.fetch(&id(&root));
    println!(
        "GROUP failure: root fetch status {} {:?}; disposition {:?}",
        reply.status.status_code,
        reply.status.error_msgs,
        svc.disposition(&id(&root))
    );
    assert_ne!(reply.status.status_code, 0);
    assert!(attachment.is_empty());
    match svc.disposition(&id(&root)) {
        Some(Completion::AcceptedFailure(o)) => {
            assert_eq!((o.reason, o.phase), (ReasonCode::Engine(324), 4))
        }
        other => panic!("the root's record does not hold the cause: {other:?}"),
    }
}

#[test]
fn the_encoder_fault_is_result_encoding_at_its_own_boundary() {
    let steps = Steps::default();
    let (svc, _controller) = service(&steps);
    let (root, sender) = (fixture::params(P1, 0), fixture::params(P1, 1));
    svc.fail_next_encoding(&id(&root));
    assert_eq!(svc.exec(&root).status_code, 0);
    let last = svc.exec(&sender);
    let (reply, attachment) = svc.fetch(&id(&root));
    println!(
        "GROUP encoding: sender dispatch {} {:?}; root fetch {} {:?}; disposition {:?}",
        last.status_code,
        last.error_msgs,
        reply.status.status_code,
        reply.status.error_msgs,
        svc.disposition(&id(&root))
    );
    assert_ne!(
        last.status_code, 0,
        "the dispatch that completed the attempt replies with the encoder's failure"
    );
    assert_ne!(reply.status.status_code, 0);
    assert!(attachment.is_empty());
    match svc.disposition(&id(&root)) {
        Some(Completion::AcceptedFailure(o)) => {
            assert!(matches!(o.class, LakeClassKind::Failed));
            assert_eq!(o.phase, 4);
            let ReasonCode::Cn(reason) = o.reason else {
                panic!("not a reason of the compute node")
            };
            assert_eq!(reason.0, "cn_result_encoding");
        }
        other => panic!("no encoding failure: {other:?}"),
    }
}

#[test]
fn a_late_member_gets_what_became_of_its_attempt() {
    let steps = Steps::default();
    let (svc, controller) = service(&steps);
    let (root, sender) = (fixture::params(P1, 0), fixture::params(P1, 1));
    assert_eq!(svc.exec(&root).status_code, 0);
    assert_eq!(svc.exec(&sender).status_code, 0);
    let again = svc.exec(&sender);
    println!(
        "GROUP late: sender again {} {:?}; usage {:?}",
        again.status_code,
        again.error_msgs,
        controller.usage()
    );
    assert_ne!(again.status_code, 0);
    assert!(
        again.error_msgs.iter().any(|m| m.contains("group_closed")),
        "{:?}",
        again.error_msgs
    );
    let (reply, attachment) = svc.fetch(&id(&root));
    assert_eq!(reply.status.status_code, 0);
    assert!(!attachment.is_empty());
}

#[test]
fn unbuilt_broken_root_is_refused_immediately_without_rows() {
    let steps = Steps::default();
    let (svc, controller) = service(&steps);
    let mut root = fixture::params(P1, 0);
    root.desc_tbl = None;
    let mut sender = fixture::params(P1, 1);
    let hdfs = sender
        .fragment
        .as_mut()
        .unwrap()
        .plan
        .as_mut()
        .unwrap()
        .nodes
        .iter_mut()
        .find_map(|n| n.hdfs_scan_node.as_mut())
        .unwrap();
    hdfs.can_use_count_opt = Some(true);
    let first = svc.exec(&root);
    assert_ne!(
        first.status_code, 0,
        "an unbuilt root must not receive deployment OK"
    );
    let first_msg = first.error_msgs.join(" ");
    assert!(
        first_msg.contains("declared scan refused: failed, engine reason 33, phase 1"),
        "{first_msg}"
    );
    assert_eq!(controller.usage().parked_bytes, 0);
    assert!(steps.log.lock().unwrap().is_empty());
    let (reply, attachment) = svc.fetch(&id(&root));
    assert_ne!(reply.status.status_code, 0);
    assert!(
        reply
            .status
            .error_msgs
            .join(" ")
            .contains("declared scan refused: failed, engine reason 33, phase 1"),
        "{:?}",
        reply.status.error_msgs
    );
    assert!(attachment.is_empty());
    let Some(Completion::Refused(o)) = svc.disposition(&id(&root)) else {
        panic!(
            "expected Refused disposition for unbuilt root, got {:?}",
            svc.disposition(&id(&root))
        );
    };
    assert!(matches!(o.class, LakeClassKind::Failed));
    assert_eq!((o.reason, o.phase), (ReasonCode::Engine(33), 1));
    let late = svc.exec(&sender);
    assert_ne!(late.status_code, 0);
    assert!(
        late.error_msgs
            .join(" ")
            .contains("declared scan refused: failed, engine reason 33, phase 1"),
        "{:?}",
        late.error_msgs
    );
    assert!(steps.log.lock().unwrap().is_empty());
}

#[test]
fn c6_committed_root_pending_stops_unwind_and_after_ok_boundaries() {
    use starrocks_plan_translator::CnReason;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    #[derive(Clone, Copy)]
    enum Mode {
        CancelBeforeRegister,
        CancelAfterRegister,
        UnwindBeforeHandover,
        AfterOk,
    }

    struct Handoff {
        mode: Mode,
        controller: QueryController<Steps, SystemClock>,
        expected_root: InstanceId,
        events: Mutex<Vec<&'static str>>,
    }

    impl std::fmt::Debug for Handoff {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Handoff")
        }
    }

    impl GroupRootHandoff for Handoff {
        fn before_register(&self, attempt: AttemptId, instance: InstanceId) {
            assert_eq!(instance, self.expected_root);
            assert_eq!(
                self.controller.usage().parked_owners,
                1,
                "handoff hook entered without a genuinely built, parked root"
            );
            self.events.lock().unwrap().push("before");
            match self.mode {
                Mode::CancelBeforeRegister => self.controller.cancel(attempt),
                Mode::UnwindBeforeHandover => panic!("c6_post_commit_panic_sentinel"),
                Mode::CancelAfterRegister | Mode::AfterOk => {}
            }
        }

        fn after_register(&self, attempt: AttemptId, instance: InstanceId) {
            assert_eq!(instance, self.expected_root);
            self.events.lock().unwrap().push("after");
            if matches!(self.mode, Mode::CancelAfterRegister) {
                self.controller.cancel(attempt);
            }
        }
    }

    let root = fixture::params(P1, 0);
    let root_id = id(&root);

    // 1 & 2: Cancel at before_register and after_register (where on_stop removes group_roots entry).
    for mode in [Mode::CancelBeforeRegister, Mode::CancelAfterRegister] {
        let steps = Steps::default();
        let (mut svc, controller) = service(&steps);
        let handoff = Arc::new(Handoff {
            mode,
            controller: controller.clone(),
            expected_root: root_id,
            events: Mutex::new(vec![]),
        });
        svc.observe_group_root(handoff.clone());
        let status = svc.exec(&root);
        assert_ne!(
            status.status_code, 0,
            "pending committed root must return failed when cancelled during handoff"
        );
        let msg = status.error_msgs.join(" ");
        assert!(
            msg.contains("declared scan failed: cancelled, cancelled, phase 4"),
            "{msg}"
        );
        assert_eq!(*handoff.events.lock().unwrap(), ["before", "after"]);
        let (reply, attachment) = svc.fetch(&root_id);
        assert_ne!(reply.status.status_code, 0);
        assert!(
            reply
                .status
                .error_msgs
                .join(" ")
                .contains("declared scan failed: cancelled, cancelled, phase 4"),
            "{:?}",
            reply.status.error_msgs
        );
        assert!(attachment.is_empty());
        let Some(Completion::AcceptedFailure(o)) = svc.disposition(&root_id) else {
            panic!(
                "expected AcceptedFailure on pending cancel, got {:?}",
                svc.disposition(&root_id)
            );
        };
        assert!(matches!(o.class, LakeClassKind::Cancelled));
        assert_eq!(
            (o.reason, o.phase),
            (ReasonCode::Cn(CnReason::CANCELLED), 4)
        );
        assert_eq!(controller.usage().parked_owners, 0);
        assert_eq!(*steps.log.lock().unwrap(), ["build", "release"]);
    }

    // 3: Unwind before handover, after outer build commit.
    {
        let steps = Steps::default();
        let (mut svc, controller) = service(&steps);
        let handoff = Arc::new(Handoff {
            mode: Mode::UnwindBeforeHandover,
            controller: controller.clone(),
            expected_root: root_id,
            events: Mutex::new(vec![]),
        });
        svc.observe_group_root(handoff);
        let caught = catch_unwind(AssertUnwindSafe(|| svc.exec(&root)));
        let Ok(status) = caught else {
            panic!(
                "post-commit unwind before handover escaped svc.exec; disposition={:?}",
                svc.disposition(&root_id)
            );
        };
        assert_ne!(status.status_code, 0);
        let msg = status.error_msgs.join(" ");
        assert!(msg.contains("declared scan failed:"), "{msg}");
        assert!(
            !msg.contains("c6_post_commit_panic_sentinel"),
            "panic text leaked to wire: {msg}"
        );
        let (reply, attachment) = svc.fetch(&root_id);
        assert_ne!(reply.status.status_code, 0);
        let fetch_msg = reply.status.error_msgs.join(" ");
        assert!(fetch_msg.contains("declared scan failed:"), "{fetch_msg}");
        assert!(!fetch_msg.contains("c6_post_commit_panic_sentinel"));
        assert!(attachment.is_empty());
        let Some(Completion::AcceptedFailure(o)) = svc.disposition(&root_id) else {
            panic!(
                "expected AcceptedFailure on post-commit unwind, got {:?}",
                svc.disposition(&root_id)
            );
        };
        assert!(matches!(o.class, LakeClassKind::Failed));
        assert_eq!(o.phase, 4);
        assert_eq!(controller.usage().parked_owners, 0);
    }

    // 4: After-OK control — root dispatch returns OK; later cancel fails only fetch as AcceptedFailure.
    {
        let steps = Steps::default();
        let (mut svc, controller) = service(&steps);
        let handoff = Arc::new(Handoff {
            mode: Mode::AfterOk,
            controller: controller.clone(),
            expected_root: root_id,
            events: Mutex::new(vec![]),
        });
        svc.observe_group_root(handoff.clone());
        let status = svc.exec(&root);
        assert_eq!(status.status_code, 0, "{:?}", status.error_msgs);
        assert_eq!(*handoff.events.lock().unwrap(), ["before", "after"]);
        assert_eq!(controller.usage().parked_owners, 1);
        let q = &root.params.as_ref().unwrap().query_id;
        controller.cancel(controller.attempt_of((q.hi, q.lo)));
        let (reply, attachment) = svc.fetch(&root_id);
        assert_ne!(reply.status.status_code, 0);
        assert!(
            reply
                .status
                .error_msgs
                .join(" ")
                .contains("declared scan failed: cancelled, cancelled, phase 4"),
            "{:?}",
            reply.status.error_msgs
        );
        assert!(attachment.is_empty());
        let Some(Completion::AcceptedFailure(o)) = svc.disposition(&root_id) else {
            panic!(
                "expected AcceptedFailure after OK, got {:?}",
                svc.disposition(&root_id)
            );
        };
        assert!(matches!(o.class, LakeClassKind::Cancelled));
        assert_eq!(
            (o.reason, o.phase),
            (ReasonCode::Cn(CnReason::CANCELLED), 4)
        );
        assert_eq!(controller.usage().parked_owners, 0);
    }
}

struct ObservedDesc {
    instance: InstanceId,
    desc: Option<starrocks_thrift::descriptors::TDescriptorTable>,
}

struct MemberReceipts {
    receipt: Arc<AssignmentReceipt>,
    observed: Mutex<Vec<ObservedDesc>>,
}

impl MemberReceipts {
    fn new(receipt: AssignmentReceipt) -> Arc<Self> {
        Arc::new(Self {
            receipt: Arc::new(receipt),
            observed: Mutex::new(vec![]),
        })
    }

    fn desc_for(
        &self,
        instance: InstanceId,
    ) -> Option<starrocks_thrift::descriptors::TDescriptorTable> {
        self.observed
            .lock()
            .unwrap()
            .iter()
            .rev()
            .find_map(|entry| {
                (entry.instance == instance)
                    .then(|| entry.desc.clone())
                    .flatten()
            })
    }
}

impl ReceiptSource for MemberReceipts {
    fn receipt_for(
        &self,
        a: &AttemptId,
        params: &TExecPlanFragmentParams,
    ) -> Option<Arc<AssignmentReceipt>> {
        if (a.query_hi, a.query_lo, a.epoch)
            != (
                self.receipt.attempt.query_hi,
                self.receipt.attempt.query_lo,
                self.receipt.attempt.epoch,
            )
        {
            return None;
        }
        let ex = params.params.as_ref()?;
        let inst = (ex.fragment_instance_id.hi, ex.fragment_instance_id.lo);
        if !self.receipt.members.iter().any(|m| m.instance == inst) {
            return None;
        }
        self.observed.lock().unwrap().push(ObservedDesc {
            instance: InstanceId {
                hi: inst.0,
                lo: inst.1,
            },
            desc: params.desc_tbl.clone(),
        });
        Some(self.receipt.clone())
    }
}

fn service_with_receipt(
    steps: &Steps,
    receipt: AssignmentReceipt,
) -> (
    ServiceAdapter,
    QueryController<Steps, SystemClock>,
    Arc<MemberReceipts>,
) {
    let here = receipt.members[0].address;
    let epoch = receipt.attempt.epoch;
    let source = MemberReceipts::new(receipt);
    let source_dyn: Arc<dyn ReceiptSource> = source.clone();
    let host = LakeHost {
        config: fixture::host(),
        epoch,
        receipts: Some(source_dyn.clone()),
    };
    let controller = QueryController::new(
        steps.clone(),
        SystemClock,
        source_dyn,
        ControllerLimits::default(),
        here,
    )
    .with_host(fixture::host(), epoch);
    (
        ServiceAdapter::with_controller(
            Arc::new(NoExecutor),
            Arc::new(Cap),
            host,
            controller.clone(),
        ),
        controller,
        source,
    )
}

fn add_disjoint_typed_slot(
    p: &mut TExecPlanFragmentParams,
    prim: starrocks_thrift::types::TPrimitiveType,
) {
    use starrocks_thrift::descriptors::{TSlotDescriptor, TTupleDescriptor};
    use starrocks_thrift::types::{TScalarType, TTypeDesc, TTypeNode, TTypeNodeType};

    let desc = p.desc_tbl.as_mut().unwrap();
    let foreign_tuple = desc
        .tuple_descriptors
        .iter()
        .filter_map(|t| t.id)
        .max()
        .unwrap()
        + 1;
    let table_id = desc.tuple_descriptors[0].table_id;
    desc.tuple_descriptors.push(TTupleDescriptor::new(
        Some(foreign_tuple),
        Some(-1),
        Some(-1),
        table_id,
        Some(-1),
    ));
    let reused_slot = desc.slot_descriptors.as_ref().unwrap()[0].id.unwrap();
    let ty = TTypeDesc::new(Some(vec![TTypeNode::new(
        TTypeNodeType::SCALAR,
        Some(TScalarType::new(prim, None, None, None)),
        None,
        None,
    )]));
    let slot = TSlotDescriptor::new(
        Some(reused_slot),
        Some(foreign_tuple),
        Some(ty),
        Some(-1),
        Some(-1),
        Some(-1),
        Some(-1),
        Some("___count___".to_string()),
        None,
        Some(true),
        Some(false),
        Some(true),
        Some(-1),
        None,
    );
    desc.slot_descriptors.as_mut().unwrap().insert(0, slot);
}

#[test]
fn d2_unqualified_wire_refusal() {
    use starrocks_plan_translator::CnReason;
    use starrocks_thrift::plan_nodes::TSortInfo;
    use starrocks_thrift::types::TPrimitiveType;

    // 1. Real service without a controller (unbound exchange, receipt present).
    {
        let receipt = fixture::receipt(P1);
        let source = MemberReceipts::new(receipt);
        let host = LakeHost {
            config: fixture::host(),
            epoch: 1,
            receipts: Some(source),
        };
        let svc = ServiceAdapter::with_lake_host(Arc::new(NoExecutor), Arc::new(Cap), host);
        svc.set_lake_enabled(true);

        let mut root = fixture::params(P1, 0);
        add_disjoint_typed_slot(&mut root, TPrimitiveType::NULL_TYPE);
        let status = svc.exec(&root);
        assert_ne!(
            status.status_code, 0,
            "standalone unbound disjoint-null root returned OK"
        );
        let msg = status.error_msgs.join(" ");
        assert!(
            !msg.contains("TPrimitiveType"),
            "raw descriptor text leaked on standalone refusal: {msg}"
        );
        assert!(
            !msg.contains("engine reason 33"),
            "unclassified Engine(33) replaced CN topology refusal: {msg}"
        );
        assert!(
            msg.contains(
                "declared scan refused: unsupported, cn_lake_unsupported_topology, phase 2"
            ),
            "{msg}"
        );
        let (reply, attachment) = svc.fetch(&id(&root));
        assert_ne!(reply.status.status_code, 0);
        assert!(
            reply.status.error_msgs.join(" ").contains(
                "declared scan refused: unsupported, cn_lake_unsupported_topology, phase 2"
            ),
            "{:?}",
            reply.status.error_msgs
        );
        assert!(attachment.is_empty());
        let Some(Completion::Refused(o)) = svc.disposition(&id(&root)) else {
            panic!(
                "expected Refused(UNSUPPORTED_TOPOLOGY) on standalone service, got {:?}",
                svc.disposition(&id(&root))
            );
        };
        assert!(matches!(o.class, LakeClassKind::Unsupported));
        assert_eq!(
            (o.reason, o.phase),
            (ReasonCode::Cn(CnReason::UNSUPPORTED_TOPOLOGY), 2)
        );
    }

    // 2. Real service with controller (merging exchange on disjoint-null root).
    {
        let steps = Steps::default();
        let (svc, controller, _source) = service_with_receipt(&steps, fixture::receipt(P1));
        let mut root = fixture::params(P1, 0);
        add_disjoint_typed_slot(&mut root, TPrimitiveType::NULL_TYPE);
        root.fragment.as_mut().unwrap().plan.as_mut().unwrap().nodes[0]
            .exchange_node
            .as_mut()
            .unwrap()
            .sort_info = Some(TSortInfo::new(vec![], vec![], vec![], None));

        let status = svc.exec(&root);
        assert_ne!(
            status.status_code,
            0,
            "grouped merging disjoint-null root returned provisional OK (builds={})",
            steps.built.lock().unwrap().len()
        );
        let msg = status.error_msgs.join(" ");
        assert!(
            !msg.contains("TPrimitiveType"),
            "raw descriptor text leaked on grouped refusal: {msg}"
        );
        assert!(
            !msg.contains("engine reason 33"),
            "Engine(33) replaced CN topology refusal: {msg}"
        );
        assert!(
            msg.contains(
                "declared scan refused: unsupported, cn_lake_unsupported_topology, phase 2"
            ),
            "{msg}"
        );
        assert!(steps.built.lock().unwrap().is_empty());
        assert!(steps.log.lock().unwrap().is_empty());
        assert_eq!(controller.usage().parked_owners, 0);

        let (reply, attachment) = svc.fetch(&id(&root));
        assert_ne!(reply.status.status_code, 0);
        assert!(
            reply.status.error_msgs.join(" ").contains(
                "declared scan refused: unsupported, cn_lake_unsupported_topology, phase 2"
            ),
            "{:?}",
            reply.status.error_msgs
        );
        assert!(attachment.is_empty());
        let Some(Completion::Refused(o)) = svc.disposition(&id(&root)) else {
            panic!(
                "expected Refused(UNSUPPORTED_TOPOLOGY) on grouped service, got {:?}",
                svc.disposition(&id(&root))
            );
        };
        assert!(matches!(o.class, LakeClassKind::Unsupported));
        assert_eq!(
            (o.reason, o.phase),
            (ReasonCode::Cn(CnReason::UNSUPPORTED_TOPOLOGY), 2)
        );
    }
}

#[test]
fn d2_cached_receiver() {
    use starrocks_thrift::descriptors::TDescriptorTable;
    use starrocks_thrift::types::{TPrimitiveType, TUniqueId};

    let clean_root = fixture::params(P1, 0);
    let q = &clean_root.params.as_ref().unwrap().query_id;
    let query = (q.hi, q.lo);

    // Clean baseline root build record.
    let clean_record = {
        let steps = Steps::default();
        let (svc, controller, _) = service_with_receipt(&steps, fixture::receipt(P1));
        let status = svc.exec(&clean_root);
        assert_eq!(status.status_code, 0, "{:?}", status.error_msgs);
        assert_eq!(steps.built.lock().unwrap().len(), 1);
        assert_eq!(controller.usage().parked_owners, 1);
        controller.cancel(controller.attempt_of(query));
        assert_eq!(controller.usage().parked_owners, 0);
        assert_eq!(*steps.log.lock().unwrap(), ["build", "release"]);
        steps.built.lock().unwrap().pop().unwrap()
    };

    let mut inline_root = clean_root.clone();
    add_disjoint_typed_slot(&mut inline_root, TPrimitiveType::NULL_TYPE);
    let full_desc = inline_root.desc_tbl.clone().unwrap();

    // Arm 1: Inline disjoint-null receiver on fresh service state.
    let inline_record = {
        let steps = Steps::default();
        let (svc, controller, _) = service_with_receipt(&steps, fixture::receipt(P1));
        let status = svc.exec(&inline_root);
        assert_eq!(status.status_code, 0, "{:?}", status.error_msgs);
        assert_eq!(
            steps.built.lock().unwrap().len(),
            1,
            "inline disjoint-null root returned OK with zero builds"
        );
        assert_eq!(controller.usage().parked_owners, 1);
        controller.cancel(controller.attempt_of(query));
        assert_eq!(controller.usage().parked_owners, 0);
        assert_eq!(*steps.log.lock().unwrap(), ["build", "release"]);
        steps.built.lock().unwrap().pop().unwrap()
    };

    // Arm 2: Cached-reference disjoint-null receiver on fresh service state primed via a nonmember request.
    let cached_record = {
        let steps = Steps::default();
        let (svc, controller, source) = service_with_receipt(&steps, fixture::receipt(P1));

        let mut primer = inline_root.clone();
        primer.fragment = None;
        primer.params.as_mut().unwrap().fragment_instance_id = TUniqueId::new(99, 99);
        let prime_status = svc.exec(&primer);
        assert_ne!(prime_status.status_code, 0);
        assert_eq!(controller.usage().live_attempts, 0);
        assert!(steps.built.lock().unwrap().is_empty());

        let mut cached_root = inline_root.clone();
        cached_root.desc_tbl = Some(TDescriptorTable::new(None, vec![], None, Some(true)));
        let status = svc.exec(&cached_root);
        assert_eq!(status.status_code, 0, "{:?}", status.error_msgs);
        assert_eq!(
            steps.built.lock().unwrap().len(),
            1,
            "cached disjoint-null root returned OK with zero builds"
        );
        assert_eq!(source.desc_for(id(&cached_root)), Some(full_desc));
        assert_eq!(controller.usage().parked_owners, 1);
        controller.cancel(controller.attempt_of(query));
        assert_eq!(controller.usage().parked_owners, 0);
        assert_eq!(*steps.log.lock().unwrap(), ["build", "release"]);
        steps.built.lock().unwrap().pop().unwrap()
    };

    assert!(!inline_record.producer);
    assert_eq!(inline_record, clean_record);
    assert_eq!(cached_record, inline_record);
}

#[test]
fn d2_cached_sender() {
    use starrocks_plan_translator::CnReason;
    use starrocks_thrift::descriptors::TDescriptorTable;
    use starrocks_thrift::types::TPrimitiveType;

    // 1. Inline P1 root with disjoint materialized NULL_TYPE -> reference-only P1 sender sees full table and refuses UNSUPPORTED_SCAN / 2.
    {
        let steps = Steps::default();
        let (svc, controller, source) = service_with_receipt(&steps, fixture::receipt(P1));
        let mut root = fixture::params(P1, 0);
        add_disjoint_typed_slot(&mut root, TPrimitiveType::NULL_TYPE);
        let full_desc = root.desc_tbl.clone().unwrap();

        let r_status = svc.exec(&root);
        assert_eq!(r_status.status_code, 0, "{:?}", r_status.error_msgs);
        assert_eq!(
            steps.built.lock().unwrap().len(),
            1,
            "inline root returned OK without building"
        );
        assert!(!steps.built.lock().unwrap()[0].producer);
        assert_eq!(controller.usage().parked_owners, 1);

        let mut sender = fixture::params(P1, 1);
        sender.desc_tbl = Some(TDescriptorTable::new(None, vec![], None, Some(true)));
        let s_status = svc.exec(&sender);
        assert_eq!(source.desc_for(id(&sender)), Some(full_desc));
        assert_ne!(s_status.status_code, 0);
        assert!(
            s_status
                .error_msgs
                .join(" ")
                .contains("cn_lake_unsupported_scan"),
            "{:?}",
            s_status.error_msgs
        );
        assert_eq!(
            steps.built.lock().unwrap().len(),
            1,
            "sender must not build when restored table contains NULL_TYPE"
        );
        assert_eq!(*steps.log.lock().unwrap(), ["build", "release"]);
        assert_eq!(controller.usage().parked_owners, 0);

        let (reply, attachment) = svc.fetch(&id(&root));
        assert_ne!(reply.status.status_code, 0);
        assert!(attachment.is_empty());
        assert!(
            reply
                .status
                .error_msgs
                .join(" ")
                .contains("cn_lake_unsupported_scan"),
            "{:?}",
            reply.status.error_msgs
        );
        match svc.disposition(&id(&root)) {
            Some(Completion::AcceptedFailure(o)) => {
                assert!(matches!(o.class, LakeClassKind::Unsupported));
                assert_eq!(
                    (o.reason, o.phase),
                    (ReasonCode::Cn(CnReason::UNSUPPORTED_SCAN), 2)
                );
            }
            other => panic!("expected AcceptedFailure(UNSUPPORTED_SCAN/2), got {other:?}"),
        }
    }

    // 2. Positive twin: changing only the disjoint slot's primitive to BIGINT lets the reference-only sender build and succeed.
    {
        let steps = Steps::default();
        let (svc, controller, source) = service_with_receipt(&steps, fixture::receipt(P1));
        let mut root = fixture::params(P1, 0);
        add_disjoint_typed_slot(&mut root, TPrimitiveType::BIGINT);
        let full_desc = root.desc_tbl.clone().unwrap();

        let r_status = svc.exec(&root);
        assert_eq!(r_status.status_code, 0, "{:?}", r_status.error_msgs);
        assert_eq!(steps.built.lock().unwrap().len(), 1);

        let mut sender = fixture::params(P1, 1);
        sender.desc_tbl = Some(TDescriptorTable::new(None, vec![], None, Some(true)));
        let s_status = svc.exec(&sender);
        assert_eq!(s_status.status_code, 0, "{:?}", s_status.error_msgs);
        assert_eq!(source.desc_for(id(&sender)), Some(full_desc));
        {
            let built = steps.built.lock().unwrap();
            assert_eq!(built.len(), 2);
            assert!(!built[0].producer && built[1].producer);
        }
        let (reply, attachment) = svc.fetch(&id(&root));
        assert_eq!(reply.status.status_code, 0);
        assert!(!attachment.is_empty());
        let usage = controller.usage();
        assert_eq!(
            (usage.live_attempts, usage.parked_owners, usage.credits),
            (0, 0, 0)
        );
    }
}

#[test]
fn c6_p7_cached_sender_after_inline_root() {
    use starrocks_plan_translator::CnReason;
    use starrocks_thrift::descriptors::TDescriptorTable;
    use std::fs;
    use thrift::protocol::{TBinaryInputProtocol, TSerializable};

    let name = "P7-count-pilot-default";
    let decode = |idx: usize| {
        let bytes = fs::read(fixture::directory().join(format!("{name}-{idx}.bin"))).unwrap();
        TExecPlanFragmentParams::read_from_in_protocol(&mut TBinaryInputProtocol::new(
            bytes.as_slice(),
            true,
        ))
        .unwrap()
    };
    let root = decode(0);
    let mut sender = decode(1);
    let full_desc = root.desc_tbl.clone().unwrap();
    assert!(
        full_desc
            .slot_descriptors
            .as_ref()
            .unwrap()
            .iter()
            .any(|s| s.parent == Some(0) && s.id == Some(8)),
        "frozen P7 root descriptor table must carry sender slot (0, 8)"
    );
    sender.desc_tbl = Some(TDescriptorTable::new(None, vec![], None, Some(true)));

    let steps = Steps::default();
    let (svc, controller, source) = service_with_receipt(&steps, fixture::receipt(name));
    let r_status = svc.exec(&root);
    assert_eq!(r_status.status_code, 0, "{:?}", r_status.error_msgs);
    assert_eq!(
        steps.built.lock().unwrap().len(),
        1,
        "frozen P7 inline root must genuinely build"
    );
    assert_eq!(controller.usage().parked_owners, 1);

    let s_status = svc.exec(&sender);
    assert_eq!(source.desc_for(id(&sender)), Some(full_desc));
    assert_ne!(s_status.status_code, 0);
    assert!(
        s_status
            .error_msgs
            .join(" ")
            .contains("cn_lake_unsupported_scan"),
        "{:?}",
        s_status.error_msgs
    );
    assert_eq!(steps.built.lock().unwrap().len(), 1);
    assert_eq!(*steps.log.lock().unwrap(), ["build", "release"]);
    assert_eq!(controller.usage().parked_owners, 0);

    let (reply, attachment) = svc.fetch(&id(&root));
    assert_ne!(reply.status.status_code, 0);
    assert!(attachment.is_empty());
    assert!(
        reply
            .status
            .error_msgs
            .join(" ")
            .contains("cn_lake_unsupported_scan"),
        "{:?}",
        reply.status.error_msgs
    );
    match svc.disposition(&id(&root)) {
        Some(Completion::AcceptedFailure(o)) => {
            assert!(matches!(o.class, LakeClassKind::Unsupported));
            assert_eq!(
                (o.reason, o.phase),
                (ReasonCode::Cn(CnReason::UNSUPPORTED_SCAN), 2)
            );
        }
        other => panic!("expected AcceptedFailure(UNSUPPORTED_SCAN/2), got {other:?}"),
    }
}
