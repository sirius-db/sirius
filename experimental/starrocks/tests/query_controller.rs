// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#[path = "../crates/starrocks-plan-translator/tests/fixtures/lake/fixture.rs"]
mod fixture;

use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
#[cfg(feature = "testing")]
use sirius_starrocks_cn::StoreSetHandle;
use sirius_starrocks_cn::{
    AttemptId, Clock, ControllerLimits, DispatchReply, FetchReply, FragmentResult, InstanceId,
    QueryController, ReceiptSource, StepExecutor, Submission,
};
use starrocks_plan_translator::{
    AssignmentReceipt, AttemptKey, CnReason, LakeClassKind, LakeOutcome, ReasonCode,
};
use starrocks_thrift::internal_service::TExecPlanFragmentParams;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

const P1: &str = "P1-default";
const GUARD: Duration = Duration::from_secs(8);
type Ticket = (i64, i64, u64);
fn key(a: &AttemptId) -> Ticket {
    (a.query_hi, a.query_lo, a.epoch)
}
fn ticket((query_hi, query_lo, epoch): Ticket) -> AttemptId {
    AttemptId {
        query_hi,
        query_lo,
        epoch,
    }
}
fn id(p: &TExecPlanFragmentParams) -> InstanceId {
    let i = &p.params.as_ref().unwrap().fragment_instance_id;
    InstanceId { hi: i.hi, lo: i.lo }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Build,
    Accepted,
    Prepare,
    Run,
    Transferred,
    Closed,
    Take,
    Release,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Code {
    Engine(u16),
    Cn(&'static str),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cause(u8, Code, u8);
impl Cause {
    fn outcome(self) -> LakeOutcome {
        LakeOutcome {
            class: match self.0 {
                0 => LakeClassKind::Invalid,
                1 => LakeClassKind::Unsupported,
                2 => LakeClassKind::Failed,
                3 => LakeClassKind::Cancelled,
                n => LakeClassKind::Unknown(n),
            },
            reason: match self.1 {
                Code::Engine(n) => ReasonCode::Engine(n),
                Code::Cn(s) => ReasonCode::Cn(CnReason(s)),
            },
            phase: self.2,
        }
    }
    fn read(o: &LakeOutcome) -> Self {
        Self(
            match &o.class {
                LakeClassKind::Invalid => 0,
                LakeClassKind::Unsupported => 1,
                LakeClassKind::Failed => 2,
                LakeClassKind::Cancelled => 3,
                LakeClassKind::Unknown(n) => *n,
            },
            match &o.reason {
                ReasonCode::Engine(n) => Code::Engine(*n),
                ReasonCode::Cn(r) => Code::Cn(r.0),
            },
            o.phase,
        )
    }
}
fn cn(c: u8, r: CnReason, phase: u8) -> Cause {
    Cause(c, Code::Cn(r.0), phase)
}
fn rejected(r: DispatchReply) -> Cause {
    match r {
        DispatchReply::Refused(o) => Cause::read(&o),
        _ => panic!("expected refusal before acceptance"),
    }
}
fn accepted(r: DispatchReply) {
    assert!(matches!(r, DispatchReply::Accepted));
}

#[derive(Default, Debug)]
struct Gate {
    state: Mutex<(bool, bool)>,
    cv: Condvar,
}
impl Gate {
    fn enter(&self) {
        let mut s = self.state.lock().unwrap();
        s.0 = true;
        self.cv.notify_all();
        assert!(
            self.cv.wait_timeout_while(s, GUARD, |s| !s.1).unwrap().0.1,
            "unreleased test gate"
        );
    }
    fn wait(&self) {
        assert!(
            self.cv
                .wait_timeout_while(self.state.lock().unwrap(), GUARD, |s| !s.0)
                .unwrap()
                .0
                .0,
            "expected worker event never entered"
        );
    }
    fn release(&self) {
        self.state.lock().unwrap().1 = true;
        self.cv.notify_all();
    }
}
struct OpenOnDrop(Arc<Gate>);
impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        self.0.release();
    }
}
#[derive(Debug, Clone)]
struct Rule {
    ticket: Ticket,
    producer: bool,
    op: Op,
    hold: Option<Arc<Gate>>,
    fault: Option<Cause>,
}
#[derive(Debug, Clone, Default)]
struct Fake {
    work: Arc<Mutex<Vec<(Ticket, bool, Op)>>>,
    rules: Arc<Mutex<Vec<Rule>>>,
    edges: Arc<Mutex<Vec<(u64, u64, u32)>>>,
    stores: Arc<Mutex<Vec<(Ticket, usize)>>>,
    empty: bool,
    unwind: Arc<Mutex<Option<Op>>>,
}
struct Built {
    ticket: Ticket,
    producer: bool,
    rows: Mutex<Vec<RecordBatch>>,
}
impl Fake {
    fn step(&self, t: Ticket, p: bool, op: Op) -> Result<(), LakeOutcome> {
        self.work.lock().unwrap().push((t, p, op));
        let unwind = self.unwind.lock().unwrap().take_if(|next| *next == op);
        let rule = {
            let mut rules = self.rules.lock().unwrap();
            rules
                .iter()
                .position(|r| (r.ticket, r.producer, r.op) == (t, p, op))
                .map(|i| rules.remove(i))
        };
        if let Some(g) = rule.as_ref().and_then(|r| r.hold.as_ref()) {
            g.enter();
        }
        assert!(unwind.is_none(), "test step unwound");
        if let Some(c) = rule.and_then(|r| r.fault) {
            return Err(c.outcome());
        }
        Ok(())
    }
    fn rule(&self, t: Ticket, p: bool, op: Op, hold: Option<Arc<Gate>>, fault: Option<Cause>) {
        self.rules.lock().unwrap().push(Rule {
            ticket: t,
            producer: p,
            op,
            hold,
            fault,
        });
    }
    fn count(&self, t: Ticket, p: bool, op: Op) -> usize {
        self.work
            .lock()
            .unwrap()
            .iter()
            .filter(|e| **e == (t, p, op))
            .count()
    }
}
impl StepExecutor for Fake {
    type Built = Built;
    fn build(&self, s: Submission) -> Result<Built, LakeOutcome> {
        let (t, p) = (key(&s.attempt), !s.plan.lake_scans.is_empty());
        self.stores
            .lock()
            .unwrap()
            .push((t, s.stores.as_ref().map_or(0, |o| Arc::as_ptr(o) as usize)));
        if !p {
            assert_eq!(
                s.plan.stream_inputs.len(),
                1,
                "root did not bind its exchange"
            );
        }
        self.step(t, p, Op::Build)?;
        Ok(Built {
            ticket: t,
            producer: p,
            rows: Mutex::new(vec![]),
        })
    }
    fn prepare(&self, b: &Built) -> Result<(), LakeOutcome> {
        self.step(b.ticket, b.producer, Op::Prepare)
    }
    fn run(&self, b: &Built) -> Result<(), LakeOutcome> {
        self.step(b.ticket, b.producer, Op::Run)?;
        if b.producer && !self.empty {
            let schema = Arc::new(Schema::new(vec![Field::new(
                "witness",
                DataType::Int64,
                false,
            )]));
            b.rows.lock().unwrap().push(
                RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![17_i64]))])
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
        assert!(a.producer && !b.producer);
        assert_eq!(a.ticket, b.ticket);
        self.edges.lock().unwrap().push((source, input, sender));
        let mut batches = std::mem::take(&mut *a.rows.lock().unwrap());
        let n = batches.len();
        b.rows.lock().unwrap().append(&mut batches);
        self.step(a.ticket, true, Op::Transferred)?; // receiver already owns the batch; sender not closed
        self.step(a.ticket, true, Op::Closed)?;
        Ok(n)
    }
    fn take_result(&self, b: &Built) -> Result<FragmentResult, LakeOutcome> {
        assert!(!b.producer);
        self.step(b.ticket, false, Op::Take)?;
        Ok(FragmentResult::new(std::mem::take(
            &mut *b.rows.lock().unwrap(),
        )))
    }
    fn release(&self, b: Built) {
        self.step(b.ticket, b.producer, Op::Release).unwrap();
    }
}
#[derive(Clone)]
struct Time(Arc<Mutex<Instant>>);
impl Clock for Time {
    fn now(&self) -> Instant {
        *self.0.lock().unwrap()
    }
}
#[derive(Default)]
struct Receipts(Mutex<HashMap<Ticket, Arc<AssignmentReceipt>>>);
impl ReceiptSource for Receipts {
    fn receipt_for(
        &self,
        a: &AttemptId,
        _: &TExecPlanFragmentParams,
    ) -> Option<Arc<AssignmentReceipt>> {
        self.0.lock().unwrap().get(&key(a)).cloned()
    }
}
type Controller = QueryController<Fake, Time>;
type Notices = Arc<Mutex<Vec<(Ticket, Option<Cause>)>>>;
struct Rig {
    c: Arc<Controller>,
    f: Fake,
    time: Time,
    auth: Arc<Receipts>,
    notifications: Notices,
}
impl Rig {
    fn new(empty: bool) -> Self {
        Self::at(
            empty,
            fixture::cell(P1)["evidence"]["members"][0]["address"]
                .as_str()
                .unwrap()
                .parse()
                .unwrap(),
        )
    }
    fn at(empty: bool, addr: std::net::SocketAddr) -> Self {
        Self::with_budget(empty, addr, 1 << 20)
    }
    fn with_budget(empty: bool, addr: std::net::SocketAddr, parked_bytes: usize) -> Self {
        let f = Fake {
            empty,
            ..Default::default()
        };
        let time = Time(Arc::new(Mutex::new(Instant::now())));
        let auth = Arc::new(Receipts::default());
        let notifications = Arc::new(Mutex::new(vec![]));
        let c = Arc::new(
            Controller::new(
                f.clone(),
                time.clone(),
                auth.clone(),
                ControllerLimits {
                    attempts: 8,
                    parked_bytes,
                    member_wait: Duration::from_secs(4),
                    terminal_retention: Duration::from_secs(8),
                },
                addr,
            )
            .with_host(fixture::host(), 1),
        );
        let notices = notifications.clone();
        c.on_stop_notification(Box::new(move |a, cause| {
            notices
                .lock()
                .unwrap()
                .push((key(&a), cause.as_ref().map(Cause::read)));
        }));
        let fake = f.clone();
        let source = id(&fixture::params(P1, 1));
        c.on_accepted(Box::new(move |a, i| {
            let _ = fake.step(
                key(&a),
                i.hi == source.hi && i.lo == source.lo,
                Op::Accepted,
            );
        }));
        Self {
            c,
            f,
            time,
            auth,
            notifications,
        }
    }
    fn open(&self) -> Ticket {
        self.amended(|_| {})
    }
    fn amended(&self, edit: impl FnOnce(&mut AssignmentReceipt)) -> Ticket {
        let pinned = fixture::ticket(P1);
        let a = self.c.open_attempt((pinned.query_hi, pinned.query_lo));
        let mut r = fixture::receipt(P1);
        r.attempt = AttemptKey {
            query_hi: a.query_hi,
            query_lo: a.query_lo,
            epoch: a.epoch,
        };
        edit(&mut r);
        let t = key(&a);
        self.auth.0.lock().unwrap().insert(t, Arc::new(r));
        t
    }
    fn post(&self, t: Ticket, p: TExecPlanFragmentParams) -> mpsc::Receiver<DispatchReply> {
        let c = self.c.clone();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(c.dispatch(ticket(t), &p));
        });
        rx
    }
    fn send(&self, t: Ticket, i: usize) -> DispatchReply {
        self.post(t, fixture::params(P1, i))
            .recv_timeout(GUARD)
            .unwrap()
    }
    fn fetch(&self, t: Ticket) -> FetchReply {
        self.c.fetch(ticket(t), id(&fixture::params(P1, 0)))
    }
    fn failure(&self, t: Ticket) -> Cause {
        match self.fetch(t) {
            FetchReply::Failed(o) => Cause::read(&o),
            _ => panic!("no failed root"),
        }
    }
    fn rows(&self, t: Ticket) -> Vec<i64> {
        let deadline = Instant::now() + GUARD;
        loop {
            match self.fetch(t) {
                FetchReply::NotReady if Instant::now() < deadline => thread::yield_now(),
                FetchReply::Rows(r) => {
                    return r
                        .batches()
                        .iter()
                        .flat_map(|b| {
                            b.column(0)
                                .as_any()
                                .downcast_ref::<Int64Array>()
                                .unwrap()
                                .values()
                                .iter()
                                .copied()
                        })
                        .collect();
                }
                _ => panic!("no complete successful root by deadline"),
            }
        }
    }
    fn advance(&self, secs: u64) {
        *self.time.0.lock().unwrap() += Duration::from_secs(secs);
        self.c.tick();
    }
}

#[test]
fn q01_q02_either_member_can_arrive_first_and_an_empty_sender_still_closes() {
    for empty in [false, true] {
        for first in [0, 1] {
            let r = Rig::new(empty);
            let t = r.open();
            accepted(r.send(t, first));
            if first == 0 {
                assert!(matches!(r.fetch(t), FetchReply::NotReady));
                assert_eq!(r.f.count(t, false, Op::Run), 0);
            }
            accepted(r.send(t, 1 - first));
            assert_eq!(r.rows(t), if empty { vec![] } else { vec![17] });
            for p in [false, true] {
                assert_eq!(r.f.count(t, p, Op::Build), 1);
                assert_eq!(r.f.count(t, p, Op::Run), 1);
            }
            let edges = r.f.edges.lock().unwrap();
            let &[(_, input, sender)] = edges.as_slice() else {
                panic!("not one relay")
            };
            assert_eq!((input, sender), (1, 0));
            assert_eq!(r.f.count(t, true, Op::Closed), 1);
            assert_eq!(r.f.count(t, false, Op::Take), 1);
        }
    }
}

#[test]
fn q03_isolated_membership_and_topology_refusals() {
    for mode in 0..10 {
        let r = Rig::new(false);
        let t = r.amended(|a| match mode {
            3 => a.members[0].address = "192.0.2.233:8060".parse().unwrap(),
            6 => a.members[1]
                .required_services
                .push("runtime-filter-coordinator".into()),
            8 => {
                let (root, rest) = a.members.split_first_mut().unwrap();
                std::mem::swap(&mut root.role, &mut rest[0].role);
            }
            _ => {}
        });
        let mut good_root = fixture::params(P1, 0);
        let mut good_leaf = fixture::params(P1, 1);
        for p in [&mut good_root, &mut good_leaf] {
            let e = p.params.as_mut().unwrap();
            e.query_id.hi += 9;
            e.fragment_instance_id.hi += 9;
            for dest in e.destinations.iter_mut().flatten() {
                dest.fragment_instance_id.hi += 9;
            }
        }
        let q = &good_root.params.as_ref().unwrap().query_id;
        let good = r.c.open_attempt((q.hi, q.lo));
        let mut authority = fixture::receipt(P1);
        authority.attempt = AttemptKey {
            query_hi: q.hi,
            query_lo: q.lo,
            epoch: good.epoch,
        };
        for m in &mut authority.members {
            m.instance.0 += 9;
            if let Some(d) = &mut m.sends_to {
                d.0 += 9;
            }
        }
        for s in &mut authority.scans {
            s.instance.0 += 9;
        }
        let gt = key(&good);
        r.auth.0.lock().unwrap().insert(gt, Arc::new(authority));
        accepted(r.post(gt, good_root).recv_timeout(GUARD).unwrap());
        let mut p = fixture::params(P1, 1);
        let ex = p.params.as_mut().unwrap();
        let sink = p
            .fragment
            .as_mut()
            .unwrap()
            .output_sink
            .as_mut()
            .unwrap()
            .stream_sink
            .as_mut()
            .unwrap();
        match mode {
            0 => ex.destinations.as_mut().unwrap()[0].fragment_instance_id.lo += 9,
            1 => {
                accepted(r.send(t, 1));
            }
            2 => {
                p = fixture::params(P1, 0);
                p.params.as_mut().unwrap().per_exch_num_senders.insert(1, 2);
            }
            3 => {
                ex.destinations.as_mut().unwrap()[0]
                    .brpc_server
                    .as_mut()
                    .unwrap()
                    .hostname = "192.0.2.233".into()
            }
            4 => {
                sink.output_partition.type_ =
                    starrocks_thrift::partitions::TPartitionType::HASH_PARTITIONED
            }
            5 => sink.is_merge = Some(true),
            7 => {
                r.auth.0.lock().unwrap().remove(&t);
            }
            9 => {
                // A second instance claims the already occupied sender slot. Distinguish
                // replaying the first finst_id (mode 1) from reusing only its sender ID.
                accepted(r.send(t, 1));
                p.params.as_mut().unwrap().fragment_instance_id.lo += 100;
            }
            _ => {}
        }
        let got = rejected(r.post(t, p).recv_timeout(GUARD).unwrap());
        let want = match mode {
            0..=2 | 8 | 9 => cn(0, CnReason::INVALID_ASSIGNMENT, 1),
            7 => cn(1, CnReason::MISSING_EVIDENCE, 2),
            _ => cn(1, CnReason::UNSUPPORTED_TOPOLOGY, 2),
        };
        assert_eq!(got, want);
        assert_eq!(r.f.count(t, false, Op::Take), 0);
        accepted(r.post(gt, good_leaf).recv_timeout(GUARD).unwrap());
        let mut gid = id(&fixture::params(P1, 0));
        gid.hi += 9;
        let FetchReply::Rows(rows) = r.c.fetch(good, gid) else {
            panic!("peer attempt poisoned")
        };
        assert_eq!(
            rows.batches()
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>(),
            1
        );
    }
}

#[test]
fn q04_q05_q06_first_worker_error_survives_cleanup_stop_and_late_arrival() {
    for (op, p, why) in [
        (Op::Build, true, Cause(0, Code::Engine(223), 2)),
        (Op::Run, true, Cause(1, Code::Engine(324), 4)),
        (Op::Transferred, true, Cause(0, Code::Engine(325), 4)),
        (Op::Take, false, Cause(200, Code::Engine(65000), 9)),
    ] {
        let r = Rig::new(false);
        let t = r.open();
        accepted(r.send(t, 0));
        let g = Arc::new(Gate::default());
        let _release = OpenOnDrop(g.clone());
        r.f.rule(t, p, op, Some(g.clone()), Some(why));
        let rx = r.post(t, fixture::params(P1, 1));
        g.wait();
        assert_eq!(
            r.f.count(t, true, Op::Accepted),
            usize::from(op != Op::Build)
        );
        if op == Op::Transferred {
            assert_eq!(r.f.count(t, true, Op::Closed), 0);
            assert_eq!(r.f.count(t, false, Op::Run), 0);
        }
        g.release();
        let reply = rx.recv_timeout(GUARD).unwrap();
        if op == Op::Build {
            assert_eq!(rejected(reply), why);
        } else {
            match reply {
                DispatchReply::AcceptedFailure(o) => assert_eq!(Cause::read(&o), why),
                _ => panic!("lost entered failure"),
            }
        }
        assert_eq!(r.failure(t), why);
        assert!(r.notifications.lock().unwrap().contains(&(t, Some(why))));
        r.c.cancel(ticket(t));
        assert_eq!(r.failure(t), why);
        assert_eq!(rejected(r.send(t, 1)), why);
        assert_eq!(r.f.count(t, false, Op::Run), usize::from(op == Op::Take));
        assert_eq!(r.f.count(t, false, Op::Release), 1);
        assert_eq!(
            r.f.count(t, true, Op::Release),
            usize::from(op != Op::Build)
        );
        r.advance(9);
        assert_eq!(r.c.usage().retained_terminal, 0);
        assert!(matches!(r.fetch(t), FetchReply::Unknown));
    }
    let r = Rig::new(false);
    let t = r.open();
    accepted(r.send(t, 0));
    accepted(r.send(t, 1));
    assert_eq!(r.rows(t), [17]);
    assert_eq!(rejected(r.send(t, 0)), cn(2, CnReason::GROUP_CLOSED, 2));
}

#[test]
fn q04_blocking_build_and_accept_hooks_do_not_own_the_dispatch_lock() {
    for op in [Op::Build, Op::Accepted] {
        let r = Rig::new(false);
        let t = r.open();
        let g = Arc::new(Gate::default());
        let _release = OpenOnDrop(g.clone());
        r.f.rule(t, true, op, Some(g.clone()), None);
        let producer = r.post(t, fixture::params(P1, 1));
        g.wait();
        let owner = r.c.bound_store(ticket(t));
        assert_eq!(owner.is_some(), op == Op::Accepted);
        accepted(r.send(t, 0));
        assert!(matches!(r.fetch(t), FetchReply::NotReady));
        g.release();
        accepted(producer.recv_timeout(GUARD).unwrap());
        assert_eq!(r.rows(t), [17]);
    }
}

#[test]
fn q07_q08_fake_clock_and_actual_parked_lease_distinguish_drain_from_expiry() {
    for first in [0, 1] {
        let r = Rig::new(false);
        let t = r.open();
        accepted(r.send(t, first));
        let lease = if first == 1 {
            Some(
                r.c.lease_parked_output(ticket(t), id(&fixture::params(P1, 1)))
                    .expect("lease the real output"),
            )
        } else {
            None
        };
        r.advance(3);
        assert_eq!(r.c.usage().live_attempts, 1);
        r.advance(2);
        let c = r.failure(t);
        assert_eq!(c.0, 2);
        assert_eq!(
            c.1,
            Code::Cn(if first == 1 {
                CnReason::MISSING_ROOT.0
            } else {
                CnReason::MISSING_SENDER.0
            })
        );
        if lease.is_some() {
            let u = r.c.usage();
            assert!(u.parked_owners > 0 && u.credits > 0);
            assert_eq!(r.f.count(t, true, Op::Release), 0);
        }
        drop(lease);
        let u = r.c.usage();
        assert_eq!(
            (
                u.parked_owners,
                u.parked_bytes,
                u.credits,
                u.retained_terminal
            ),
            (0, 0, 0, 1)
        );
        r.advance(9);
        assert_eq!(r.c.usage().retained_terminal, 0);
    }
    let r = Rig::new(false);
    let t = r.open();
    let mut root = fixture::params(P1, 0);
    root.query_options.as_mut().unwrap().query_timeout = Some(1);
    accepted(r.post(t, root).recv_timeout(GUARD).unwrap());
    r.advance(2);
    assert_eq!(r.failure(t).1, Code::Cn(CnReason::DEADLINE.0));
}

#[test]
fn q09_cancellation_at_validation_acceptance_park_and_partial_relay() {
    for (op, phase) in [
        (Some(Op::Build), 2),
        (Some(Op::Accepted), 4),
        (None, 4),
        (Some(Op::Transferred), 4),
    ] {
        let r = Rig::new(false);
        let t = r.open();
        if op == Some(Op::Transferred) {
            accepted(r.send(t, 0));
        }
        let g = Arc::new(Gate::default());
        let _release = OpenOnDrop(g.clone());
        if let Some(op) = op {
            r.f.rule(t, true, op, Some(g.clone()), None);
        }
        let rx = r.post(t, fixture::params(P1, 1));
        if op.is_some() {
            g.wait();
        } else {
            accepted(rx.recv_timeout(GUARD).unwrap());
            assert!(r.c.usage().parked_owners > 0);
        }
        let c = r.c.clone();
        let (tx, stopped) = mpsc::channel();
        thread::spawn(move || {
            c.cancel(ticket(t));
            let _ = tx.send(());
        });
        let want = cn(3, CnReason::CANCELLED, phase);
        let deadline = Instant::now() + GUARD;
        while !r.notifications.lock().unwrap().contains(&(t, Some(want))) {
            assert!(
                Instant::now() < deadline,
                "stop preceded the expected latch"
            );
            thread::yield_now();
        }
        g.release();
        stopped.recv_timeout(GUARD).unwrap();
        if op.is_some() {
            let _ = rx.recv_timeout(GUARD).unwrap();
        }
        assert_eq!(r.failure(t), want);
        assert_eq!(r.f.count(t, false, Op::Run), 0);
        assert_eq!(r.c.usage().credits, 0);
    }
}

#[test]
fn q10_old_build_completion_fetch_and_cancel_do_not_target_the_new_ticket() {
    let r = Rig::new(false);
    let old = r.open();
    let g = Arc::new(Gate::default());
    let _release = OpenOnDrop(g.clone());
    accepted(r.send(old, 0));
    let why = Cause(0, Code::Engine(377), 2);
    r.f.rule(old, true, Op::Build, Some(g.clone()), Some(why));
    let slow = r.post(old, fixture::params(P1, 1));
    g.wait();
    let new = r.open();
    assert_ne!(old.2, new.2);
    accepted(r.send(new, 0));
    g.release();
    assert_eq!(rejected(slow.recv_timeout(GUARD).unwrap()), why);
    assert_eq!(r.failure(old), why);
    r.c.cancel(ticket(old));
    accepted(r.send(new, 1));
    assert_eq!(r.rows(new), [17]);
    assert!(!r.notifications.lock().unwrap().iter().any(|n| n.0 == new));
}

#[test]
fn q10_untagged_fetch_cannot_choose_between_two_wire_visible_generations() {
    let r = Rig::new(false);
    let old = r.open();
    accepted(r.send(old, 0));
    r.c.cancel(ticket(old));
    let new = r.open();
    assert_ne!(old.2, new.2);
    accepted(r.send(new, 0));
    assert!(matches!(
        r.c.fetch_wire(id(&fixture::params(P1, 0))),
        FetchReply::Ambiguous
    ));
    assert!(matches!(r.fetch(new), FetchReply::NotReady));
    accepted(r.send(new, 1));
    assert_eq!(r.rows(new), [17]);
}

#[cfg(feature = "testing")]
#[test]
fn q11_provisional_candidate_owner_is_committed_once_and_only_after_build() {
    use sirius_starrocks_cn::testing::admit_scanning_candidate;
    use starrocks_plan_translator::{PlanTranslator, StoreProperties};
    let set = |host: &str| {
        StoreSetHandle::checked(&[StoreProperties::new(
            host,
            "test-region",
            "fixture-ak",
            "fixture-sk",
            "s3://fixture-bucket-1/",
        )])
        .unwrap()
    };
    for fail in [false, true] {
        let r = Rig::new(false);
        let t = r.open();
        let a = set("http://192.0.2.3:81");
        let b = set("http://192.0.2.3:81");
        let other = set("http://192.0.2.4:81");
        assert!(!Arc::ptr_eq(&a, &b));
        let n = "P1-single";
        let plan = Arc::new(
            PlanTranslator::new()
                .translate_fragment_with_receipt(
                    &fixture::params(n, 0),
                    &fixture::host(),
                    &fixture::ticket(n),
                    Some(&fixture::receipt(n)),
                )
                .unwrap(),
        );
        let submit = |stores| {
            let c = r.c.clone();
            let plan = plan.clone();
            let (tx, rx) = mpsc::channel();
            thread::spawn(move || {
                let sub = Submission {
                    attempt: ticket(t),
                    instance: id(&fixture::params(P1, 1)),
                    plan,
                    stores: Some(stores),
                };
                let _ = tx.send(admit_scanning_candidate(&c, sub));
            });
            rx
        };
        let g = Arc::new(Gate::default());
        let _release = OpenOnDrop(g.clone());
        let bad = Cause(2, Code::Engine(714), 2);
        r.f.rule(t, true, Op::Build, Some(g.clone()), fail.then_some(bad));
        let first = submit(a.clone());
        g.wait();
        assert!(r.c.bound_store(ticket(t)).is_none());
        assert!(
            r.f.stores
                .lock()
                .unwrap()
                .contains(&(t, Arc::as_ptr(&a) as usize))
        );
        if fail {
            g.release();
            assert_eq!(rejected(first.recv_timeout(GUARD).unwrap()), bad);
            assert!(r.c.bound_store(ticket(t)).is_none());
            assert_eq!(r.failure(t), bad);
            continue;
        }
        let race = submit(other);
        g.release();
        accepted(first.recv_timeout(GUARD).unwrap());
        assert_eq!(
            rejected(race.recv_timeout(GUARD).unwrap()),
            cn(0, CnReason::STORE_SET_MISMATCH, 2)
        );
        // A conflict can terminate an attempt. Exercise equal-owner reuse independently.
        let t2 = r.open();
        let make = |v: Arc<StoreSetHandle>| Submission {
            attempt: ticket(t2),
            instance: id(&fixture::params(P1, 1)),
            plan: plan.clone(),
            stores: Some(v),
        };
        accepted(admit_scanning_candidate(&r.c, make(a.clone())));
        assert!(Arc::ptr_eq(&r.c.bound_store(ticket(t2)).unwrap(), &a));
        accepted(admit_scanning_candidate(&r.c, make(b)));
        assert!(Arc::ptr_eq(&r.c.bound_store(ticket(t2)).unwrap(), &a));
        let seen: Vec<_> =
            r.f.stores
                .lock()
                .unwrap()
                .iter()
                .filter(|(t, _)| *t == t2)
                .map(|(_, o)| *o)
                .collect();
        assert_eq!(seen, [Arc::as_ptr(&a) as usize; 2]);
    }
}

fn check_p7(name: &str, n: usize, expected: CnReason) {
    use std::fs;
    use thrift::protocol::{TBinaryInputProtocol, TSerializable};
    // These are the indexed stage-2 originals, scrubbed with derive_fixtures.py.
    let mut r = fixture::receipt(name);
    assert_eq!(r.members.len(), n);
    let frames: Vec<_> = (0..n)
        .map(|i| {
            let bytes = fs::read(fixture::directory().join(format!("{name}-{i}.bin"))).unwrap();
            TExecPlanFragmentParams::read_from_in_protocol(&mut TBinaryInputProtocol::new(
                bytes.as_slice(),
                true,
            ))
            .unwrap()
        })
        .collect();
    let c = Rig::at(false, r.members[0].address);
    let a = c.c.open_attempt((r.attempt.query_hi, r.attempt.query_lo));
    r.attempt.epoch = a.epoch;
    let t = key(&a);
    c.auth.0.lock().unwrap().insert(t, Arc::new(r));
    for frame in &frames {
        match c.post(t, frame.clone()).recv_timeout(GUARD).unwrap() {
            DispatchReply::Accepted => {}
            DispatchReply::Refused(o) | DispatchReply::AcceptedFailure(o) => {
                assert_eq!(Cause::read(&o), cn(1, CnReason(expected.0), 2));
                break;
            }
        }
    }
    let FetchReply::Failed(o) = c.c.fetch(a, id(&frames[0])) else {
        panic!("unsupported graph did not fail the root")
    };
    assert_eq!(Cause::read(&o), cn(1, expected, 2));
    assert_eq!(c.f.count(t, false, Op::Take), 0);
    if n == 3 {
        assert_eq!(
            c.f.count(t, false, Op::Build) + c.f.count(t, true, Op::Build),
            0
        );
    }
}

#[test]
fn q14_count() {
    use std::fs;
    use thrift::protocol::{TBinaryInputProtocol, TSerializable};
    let name = "P7-count-pilot-default";
    let base_receipt = fixture::receipt(name);
    assert_eq!(base_receipt.members.len(), 2);
    let frames: Vec<_> = (0..2)
        .map(|i| {
            let bytes = fs::read(fixture::directory().join(format!("{name}-{i}.bin"))).unwrap();
            TExecPlanFragmentParams::read_from_in_protocol(&mut TBinaryInputProtocol::new(
                bytes.as_slice(),
                true,
            ))
            .unwrap()
        })
        .collect();
    let want = cn(1, CnReason::UNSUPPORTED_SCAN, 2);

    // Root-first on a fresh attempt: root genuinely builds, sender refuses with UNSUPPORTED_SCAN.
    {
        let mut r = base_receipt.clone();
        let c = Rig::at(false, r.members[0].address);
        let a = c.c.open_attempt((r.attempt.query_hi, r.attempt.query_lo));
        r.attempt.epoch = a.epoch;
        let t = key(&a);
        c.auth.0.lock().unwrap().insert(t, Arc::new(r));
        accepted(c.post(t, frames[0].clone()).recv_timeout(GUARD).unwrap());
        assert_eq!(
            c.f.count(t, false, Op::Build),
            1,
            "root-first must genuinely translate and build the P7-count root"
        );
        assert_eq!(
            rejected(c.post(t, frames[1].clone()).recv_timeout(GUARD).unwrap()),
            want
        );
        let FetchReply::Failed(o) = c.c.fetch(a, id(&frames[0])) else {
            panic!("unsupported count scan did not fail the root")
        };
        assert_eq!(Cause::read(&o), want);
        assert_eq!(c.f.count(t, true, Op::Build), 0);
        assert_eq!(c.f.count(t, false, Op::Run), 0);
        assert_eq!(c.f.count(t, false, Op::Take), 0);
        assert!(c.f.edges.lock().unwrap().is_empty());
        assert_eq!(c.f.count(t, false, Op::Release), 1);
        assert_eq!(c.c.usage().parked_owners, 0);
    }

    // Sender-first on a fresh attempt: sender refuses immediately without needing root deployment.
    {
        let mut r = base_receipt;
        let c = Rig::at(false, r.members[0].address);
        let a = c.c.open_attempt((r.attempt.query_hi, r.attempt.query_lo));
        r.attempt.epoch = a.epoch;
        let t = key(&a);
        c.auth.0.lock().unwrap().insert(t, Arc::new(r));
        assert_eq!(
            rejected(c.post(t, frames[1].clone()).recv_timeout(GUARD).unwrap()),
            want
        );
        let FetchReply::Failed(o) = c.c.fetch(a, id(&frames[0])) else {
            panic!("sender-first did not fail the attempt before root deployment")
        };
        assert_eq!(Cause::read(&o), want);
        assert_eq!(
            rejected(c.post(t, frames[0].clone()).recv_timeout(GUARD).unwrap()),
            want
        );
        assert_eq!(
            c.f.count(t, false, Op::Build) + c.f.count(t, true, Op::Build),
            0
        );
        assert_eq!(c.f.count(t, false, Op::Take), 0);
        assert!(c.f.edges.lock().unwrap().is_empty());
    }
}
#[test]
fn q14_group() {
    check_p7("P7-group-pilot-default", 3, CnReason::UNSUPPORTED_TOPOLOGY);
}
#[test]
fn q14_topk() {
    check_p7("P7-topk-pilot-default", 2, CnReason::UNSUPPORTED_TOPOLOGY);
}

#[test]
fn a_panicking_build_or_step_latches_peer_failure_and_releases_owners() {
    for op in [Op::Build, Op::Run] {
        let r = Rig::new(false);
        let t = r.open();
        accepted(r.send(t, 0));
        *r.f.unwind.lock().unwrap() = Some(op);
        let reply = r.send(t, 1);
        let (phase, outcome) = match (op, reply) {
            (Op::Build, DispatchReply::Refused(o)) => (2, o),
            (Op::Run, DispatchReply::AcceptedFailure(o)) => (4, o),
            _ => panic!("wrong acceptance boundary"),
        };
        let want = cn(2, CnReason::PEER_FAILURE, phase);
        assert_eq!(Cause::read(&outcome), want);
        assert_eq!(r.failure(t), want);
        assert_eq!(r.f.count(t, false, Op::Release), 1);
        assert_eq!(r.f.count(t, true, Op::Release), usize::from(op == Op::Run));
        assert_eq!(r.c.usage().credits, 0);
    }
}

#[test]
fn attempt_over_the_live_bound_does_not_evict_its_predecessor() {
    let r = Rig::new(false);
    let t = r.open();
    for _ in 1..8 {
        r.open();
    }
    let extra = r.open();
    let want = r.failure(extra);
    assert_eq!(want, cn(2, CnReason::PROCESS_LIMIT, 1));
    assert_eq!(rejected(r.send(extra, 0)), want);
    accepted(r.send(t, 0));
    accepted(r.send(t, 1));
    assert_eq!(r.rows(t), [17]);
}

#[test]
fn expired_ticket_cannot_cancel_a_new_attempt_of_the_same_query() {
    let r = Rig::new(false);
    let old = r.open();
    r.c.cancel(ticket(old));
    r.advance(9);
    assert_eq!(r.c.usage().retained_terminal, 0);
    let fresh = r.open();
    accepted(r.send(fresh, 0));
    r.c.cancel(ticket(old));
    accepted(r.send(fresh, 1));
    assert_eq!(r.rows(fresh), [17]);
}

#[test]
fn cancelled_prepare_does_not_start_the_sender_run() {
    let r = Rig::new(false);
    let t = r.open();
    let g = Arc::new(Gate::default());
    let _release = OpenOnDrop(g.clone());
    r.f.rule(t, true, Op::Prepare, Some(g.clone()), None);
    let sender = r.post(t, fixture::params(P1, 1));
    g.wait();
    r.c.cancel(ticket(t));
    g.release();
    let DispatchReply::AcceptedFailure(o) = sender.recv_timeout(GUARD).unwrap() else {
        panic!("not an accepted failure")
    };
    assert_eq!(Cause::read(&o), cn(3, CnReason::CANCELLED, 4));
    assert_eq!(r.f.count(t, true, Op::Run), 0);
}

#[test]
fn overlapping_builds_reserve_the_parked_budget_before_accepting() {
    let control = Rig::new(false);
    let t = control.open();
    accepted(control.send(t, 0));
    let bytes = control.c.usage().parked_bytes;
    assert!(bytes > 0);
    let r = Rig::with_budget(false, fixture::receipt(P1).members[0].address, bytes);
    let a = r.open();
    let b = r.open();
    let gate = Arc::new(Gate::default());
    let _release = OpenOnDrop(gate.clone());
    r.f.rule(a, false, Op::Build, Some(gate.clone()), None);
    let first = r.post(a, fixture::params(P1, 0));
    gate.wait();
    let second = r.send(b, 0);
    gate.release();
    let first = first.recv_timeout(GUARD).unwrap();
    let replies = [first, second];
    assert_eq!(
        replies
            .iter()
            .filter(|x| matches!(x, DispatchReply::Accepted))
            .count(),
        1
    );
    assert!(r.c.usage().parked_bytes <= bytes);
}

#[test]
fn an_unowned_build_keeps_its_ticket_across_retention() {
    let r = Rig::new(false);
    let t = r.open();
    let gate = Arc::new(Gate::default());
    let _release = OpenOnDrop(gate.clone());
    r.f.rule(t, false, Op::Build, Some(gate.clone()), None);
    let first = r.post(t, fixture::params(P1, 0));
    gate.wait();
    r.c.cancel(ticket(t));
    let cause = cn(3, CnReason::CANCELLED, 2);
    r.advance(9);
    assert_eq!(r.failure(t), cause);
    assert_eq!(r.c.usage().parked_owners, 0);
    assert_eq!(key(&r.c.attempt_of((t.0, t.1))), t);
    gate.release();
    assert_eq!(rejected(first.recv_timeout(GUARD).unwrap()), cause);
    assert_eq!(r.f.count(t, false, Op::Release), 1);
    r.advance(1);
    assert!(matches!(r.fetch(t), FetchReply::Unknown));
    assert_eq!(r.open(), (t.0, t.1, t.2 + 1));
}

#[test]
fn the_highest_configured_epoch_cannot_be_reissued_after_expiry() {
    let clock = Time(Arc::new(Mutex::new(Instant::now())));
    let r = fixture::receipt(P1);
    let c = Controller::new(
        Fake::default(),
        clock.clone(),
        Arc::new(Receipts::default()),
        ControllerLimits::default(),
        r.members[0].address,
    )
    .with_host(fixture::host(), u64::MAX);
    let query = (r.attempt.query_hi, r.attempt.query_lo);
    let first = c.attempt_of(query);
    assert_eq!(first.epoch, u64::MAX);
    c.cancel(first);
    *clock.0.lock().unwrap() += Duration::from_secs(61);
    c.tick();
    assert!(!c.knows(query));
    let next = c.attempt_of(query);
    // When no higher epoch is available, an old ticket must not address a new live attempt.
    assert_ne!(key(&first), key(&next));
    assert_eq!(c.usage().live_attempts, 0);
    let limit = cn(2, CnReason::PROCESS_LIMIT, 1);
    assert_eq!(rejected(c.dispatch(next, &fixture::params(P1, 0))), limit);
    let FetchReply::Failed(o) = c.fetch(next, id(&fixture::params(P1, 0))) else {
        panic!("exhausted ticket fetch did not fail with process limit");
    };
    assert_eq!(Cause::read(&o), limit);
    c.cancel(next);
}

#[test]
fn failed_or_unwound_build_returns_room_for_a_third_admission() {
    let control = Rig::new(false);
    let before = control.open();
    accepted(control.send(before, 0));
    let bytes = control.c.usage().parked_bytes;
    assert!(bytes > 0);
    for unwind in [false, true] {
        let r = Rig::with_budget(false, fixture::receipt(P1).members[0].address, bytes);
        let (first, second, third) = (r.open(), r.open(), r.open());
        let gate = Arc::new(Gate::default());
        let _release = OpenOnDrop(gate.clone());
        let ordinary_error = Cause(2, Code::Engine(33), 2);
        r.f.rule(
            first,
            false,
            Op::Build,
            Some(gate.clone()),
            Some(ordinary_error),
        );
        if unwind {
            *r.f.unwind.lock().unwrap() = Some(Op::Build);
        }
        let worker = r.post(first, fixture::params(P1, 0));
        gate.wait();
        assert_eq!(
            rejected(r.send(second, 0)),
            cn(2, CnReason::PROCESS_LIMIT, 1)
        );
        gate.release();
        let want = if unwind {
            cn(2, CnReason::PEER_FAILURE, 2)
        } else {
            ordinary_error
        };
        assert_eq!(rejected(worker.recv_timeout(GUARD).unwrap()), want);
        accepted(r.send(third, 0));
        assert_eq!(r.c.usage().parked_bytes, bytes);
        assert_eq!(r.f.count(second, false, Op::Build), 0);
    }
}

#[test]
fn c6_untranslatable_member_is_refused_immediately_without_provisional_acceptance() {
    #[derive(Clone, Copy)]
    enum Peer {
        Good,
        Other,
        ScanRefusal,
        Timeout,
        Cancel,
    }
    let ordinary = Cause(2, Code::Engine(33), 1);
    let scan = cn(1, CnReason::UNSUPPORTED_SCAN, 2);
    for (peer, root_first) in [
        (Peer::Good, true),
        (Peer::Good, false),
        (Peer::Other, true),
        (Peer::Other, false),
        (Peer::ScanRefusal, true),
        (Peer::ScanRefusal, false),
        (Peer::Timeout, true),
        (Peer::Cancel, true),
        (Peer::Cancel, false),
    ] {
        let r = Rig::new(false);
        let t = r.open();
        let mut root = fixture::params(P1, 0);
        root.desc_tbl = None; // Non-lake translation error, with a valid instance and graph.
        let mut sender = fixture::params(P1, 1);
        match peer {
            Peer::Other => sender.desc_tbl = None,
            Peer::ScanRefusal => {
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
            }
            _ => {}
        }
        let dispatch = |p| r.post(t, p).recv_timeout(GUARD).unwrap();
        if root_first {
            // Broken root arrives first: refused immediately; no provisional OK or upgrade.
            assert_eq!(rejected(dispatch(root)), ordinary);
            assert_eq!(r.failure(t), ordinary);
            assert_eq!(r.c.usage().parked_bytes, 0);
            assert_eq!(r.c.usage().parked_owners, 0);
            assert!(r.f.work.lock().unwrap().is_empty());
            match peer {
                Peer::Timeout => r.advance(5),
                Peer::Cancel => r.c.cancel(ticket(t)),
                _ => {}
            }
            assert_eq!(rejected(dispatch(sender)), ordinary);
            r.c.cancel(ticket(t));
            assert_eq!(r.failure(t), ordinary);
            assert_eq!(*r.notifications.lock().unwrap(), [(t, Some(ordinary))]);
            assert!(r.f.work.lock().unwrap().is_empty());
            assert!(r.f.edges.lock().unwrap().is_empty());
        } else if matches!(peer, Peer::Cancel) {
            // Earlier cancellation before broken root arrives preserves cancellation as winner.
            let cancelled = cn(3, CnReason::CANCELLED, 1);
            r.c.cancel(ticket(t));
            assert_eq!(rejected(dispatch(root)), cancelled);
            assert_eq!(r.failure(t), cancelled);
            assert_eq!(*r.notifications.lock().unwrap(), [(t, Some(cancelled))]);
            assert!(r.f.work.lock().unwrap().is_empty());
        } else if matches!(peer, Peer::Good) {
            // Valid sender builds, runs and parks; broken root is refused immediately and drains sender.
            accepted(dispatch(sender));
            assert_eq!(r.c.usage().parked_owners, 1);
            assert_eq!(rejected(dispatch(root)), ordinary);
            assert_eq!(r.failure(t), ordinary);
            assert_eq!(r.f.count(t, false, Op::Build), 0);
            assert_eq!(r.f.count(t, true, Op::Release), 1);
            assert_eq!(r.c.usage().parked_owners, 0);
            assert_eq!(*r.notifications.lock().unwrap(), [(t, Some(ordinary))]);
            assert!(r.f.edges.lock().unwrap().is_empty());
        } else {
            // ScanRefusal or Other sender arrives first and is refused immediately; broken root sees winner.
            let want = if matches!(peer, Peer::ScanRefusal) {
                scan
            } else {
                ordinary
            };
            assert_eq!(rejected(dispatch(sender)), want);
            assert_eq!(r.failure(t), want);
            assert_eq!(rejected(dispatch(root)), want);
            assert_eq!(*r.notifications.lock().unwrap(), [(t, Some(want))]);
            assert!(r.f.work.lock().unwrap().is_empty());
            assert!(r.f.edges.lock().unwrap().is_empty());
        }
    }
}

#[test]
fn a_peer_cannot_build_while_the_timer_settles_parked_attempts() {
    for deadline in [false, true] {
        let r = Rig::new(false);
        let tickets = [r.open(), r.open()];
        for t in tickets {
            let mut root = fixture::params(P1, 0);
            if deadline {
                root.query_options.as_mut().unwrap().query_timeout = Some(1);
            }
            accepted(r.post(t, root).recv_timeout(GUARD).unwrap());
            assert_eq!(r.f.count(t, false, Op::Build), 1);
        }
        assert_eq!(r.c.usage().parked_owners, 2);
        assert!(r.c.usage().parked_bytes > 0);
        let gate = Arc::new(Gate::default());
        let _release = OpenOnDrop(gate.clone());
        let (sent, first) = mpsc::sync_channel(1);
        let wait_once = Mutex::new(Some((sent, gate.clone())));
        r.c.on_stop_notification(Box::new(move |a, _| {
            let first = wait_once.lock().unwrap().take();
            if let Some((sent, gate)) = first {
                sent.send(key(&a)).unwrap();
                gate.enter();
            }
        }));
        *r.time.0.lock().unwrap() += Duration::from_secs(if deadline { 2 } else { 5 });
        let c = r.c.clone();
        let timer = thread::spawn(move || c.tick());
        let notified = first.recv_timeout(GUARD).unwrap();
        let other = tickets.into_iter().find(|t| *t != notified).unwrap();
        let reply = r.send(other, 1);
        gate.release();
        timer.join().unwrap();
        let want = cn(
            2,
            if deadline {
                CnReason::DEADLINE
            } else {
                CnReason::MISSING_SENDER
            },
            4,
        );
        assert_eq!(rejected(reply), want);
        assert_eq!(r.f.count(other, true, Op::Build), 0);
        for t in tickets {
            assert_eq!(r.failure(t), want);
            assert_eq!(r.f.count(t, false, Op::Release), 1);
            assert_eq!(r.f.count(t, true, Op::Build), 0);
        }
        assert_eq!(
            *r.notifications.lock().unwrap(),
            [(notified, Some(want)), (other, Some(want))]
        );
        let usage = r.c.usage();
        assert_eq!(
            (
                usage.live_attempts,
                usage.parked_owners,
                usage.parked_bytes,
                usage.credits
            ),
            (0, 0, 0, 0)
        );
    }
}
