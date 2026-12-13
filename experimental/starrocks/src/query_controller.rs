//! The controller of an attempt that has two fragment instances on this compute node.
//!
//! The frontend sends the fragments of a query one by one, in an order of its own. The graph
//! that is served here is a gather: a root with the result sink and no scan, and the one
//! sender that scans and sends everything it produces to the root's one exchange. Who the
//! members are, where they run and what they need comes from the receipt of the attempt; an
//! arrival is checked against it, and a graph without that evidence is not started.
//!
//! Everything is addressed by the ticket of the attempt and the instance. A dispatch never
//! waits for another instance: a root that arrives first is built and parked, a sender that
//! arrives first is built and run and its output is parked, and whichever arrival completes
//! the pair relays the sender's output into the root, runs the root and keeps its result for
//! the fetch — on its own thread, before its dispatch returns.
//!
//! The first cause of a failure is latched before any stop is told. Nothing that depends on
//! a member starts after the latch; a built fragment is released once, after its last use.
//! The record of an attempt that ended is kept for a while, so that a member that arrives
//! late gets the latched cause, or `group_closed` after a success.

use std::any::Any;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use starrocks_plan_translator::{
    AssignmentReceipt, AttemptKey, CnReason, ExchangeInput, HostConfig, LakeClassKind, LakeOutcome,
    MemberRole, PlanTranslator, ReasonCode, TranslateError,
};
use starrocks_thrift::internal_service::TExecPlanFragmentParams;
use starrocks_thrift::plan_nodes::TPlanNodeType;

use crate::fragment_executor::FragmentResult;
use crate::lake_host::ReceiptSource;
use crate::lake_submit::{self, AttemptId, InstanceId, StoreSetHandle, Submission};
use crate::result_store::{Ended, FragmentInstanceId, GroupRoot};

/// The steps of a fragment, as the controller drives them. An executor makes the built
/// fragment: the controller holds it between the steps and gives it back once.
pub trait StepExecutor: std::fmt::Debug + Send + Sync {
    /// A fragment that is built and has not run.
    type Built: Send;
    /// Builds the fragment of `submission` with the stores it is given. An error is a refusal:
    /// the submission is not accepted.
    fn build(&self, submission: Submission) -> Result<Self::Built, LakeOutcome>;
    /// Prepares what the declared scans of `fragment` need before they run.
    fn prepare(&self, fragment: &Self::Built) -> Result<(), LakeOutcome>;
    fn run(&self, fragment: &Self::Built) -> Result<(), LakeOutcome>;
    /// Moves what `from` produced on its stream `source_stream_id` into the stream
    /// `input_stream_id` of `to` and closes the sender `sender_id` there. Returns the number
    /// of batches moved.
    fn relay(
        &self,
        from: &Self::Built,
        source_stream_id: u64,
        to: &Self::Built,
        input_stream_id: u64,
        sender_id: u32,
    ) -> Result<usize, LakeOutcome>;
    /// The rows of a root that ran.
    fn take_result(&self, fragment: &Self::Built) -> Result<FragmentResult, LakeOutcome>;
    fn release(&self, fragment: Self::Built);
}

/// The time the controller's waits and its retention are measured with.
pub trait Clock: Send + Sync {
    fn now(&self) -> Instant;
}

/// The clock of the process.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }
}

/// The bounds of the controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControllerLimits {
    /// Attempts that have not ended.
    pub attempts: usize,
    /// What the built fragments the controller holds weigh.
    pub parked_bytes: usize,
    /// How long a member of an attempt is waited for after the first arrived.
    pub member_wait: Duration,
    /// How long the record of an attempt that ended is kept.
    pub terminal_retention: Duration,
}

impl Default for ControllerLimits {
    /// Provisional.
    fn default() -> Self {
        Self {
            attempts: 64,
            parked_bytes: 256 << 20,
            member_wait: Duration::from_secs(30),
            terminal_retention: Duration::from_secs(60),
        }
    }
}

/// What the controller holds now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ControllerUsage {
    pub live_attempts: usize,
    /// Built fragments the controller holds.
    pub parked_owners: usize,
    pub parked_bytes: usize,
    /// Uses of those fragments that have not ended: steps in flight and leases.
    pub credits: usize,
    /// Records of attempts that ended.
    pub retained_terminal: usize,
}

/// A member is accepted only when its build commits while the attempt is live.
/// An accepted root can still be waiting for its sender.
#[derive(Clone, Debug)]
pub enum DispatchReply {
    Accepted,
    /// Not accepted.
    Refused(LakeOutcome),
    /// Accepted, and the attempt failed while this dispatch was outstanding.
    AcceptedFailure(LakeOutcome),
}

/// What a fetch finds.
#[derive(Clone, Debug)]
pub enum FetchReply {
    Rows(FragmentResult),
    NotReady,
    Failed(LakeOutcome),
    Unknown,
    /// More than one attempt holds the instance: a fetch that names no attempt cannot choose.
    Ambiguous,
}

/// A use of a built fragment the controller holds: its release waits for the drop.
pub struct ParkedLease(#[allow(dead_code)] Box<dyn Any + Send>);

type AcceptedHook = Arc<dyn Fn(AttemptId, InstanceId) + Send + Sync>;
type StopHook = Arc<dyn Fn(AttemptId, Option<LakeOutcome>) + Send + Sync>;

fn outcome(class: LakeClassKind, reason: CnReason, phase: u8) -> LakeOutcome {
    LakeOutcome {
        class,
        reason: ReasonCode::Cn(reason),
        phase,
    }
}

/// The request contradicts the receipt, the ticket or the members that arrived.
fn invalid() -> LakeOutcome {
    outcome(
        LakeClassKind::Invalid,
        CnReason::INVALID_ASSIGNMENT,
        LakeOutcome::PHASE_CONSTRUCTION,
    )
}

fn topology() -> LakeOutcome {
    outcome(
        LakeClassKind::Unsupported,
        CnReason::UNSUPPORTED_TOPOLOGY,
        LakeOutcome::PHASE_VALIDATION,
    )
}

fn failed(reason: CnReason, phase: u8) -> LakeOutcome {
    outcome(LakeClassKind::Failed, reason, phase)
}

/// The name of the view a plan reads input stream `id` through: the engine's spelling.
fn stream_view(id: i32) -> String {
    format!("sirius_stream_{id}")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Root,
    Sender,
}

/// The graph of an attempt, as its receipt gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Graph {
    root: InstanceId,
    sender: InstanceId,
    /// The exchange of the root the sender feeds: also the stream of the edge.
    exchange: Option<i32>,
}

impl Graph {
    /// The two members of a gather on this node. What else a gather needs is checked with
    /// each fragment, by its translation.
    fn of(receipt: &AssignmentReceipt, here: SocketAddr) -> Result<Self, LakeOutcome> {
        let [first, second] = receipt.members.as_slice() else {
            return Err(topology());
        };
        let (root, sender) = match (first.role, second.role) {
            (MemberRole::Root, MemberRole::Sender) => (first, second),
            (MemberRole::Sender, MemberRole::Root) => (second, first),
            _ => return Err(topology()),
        };
        // Both run here: a member the receipt places elsewhere is not served.
        if root.address != here || sender.address != here {
            return Err(topology());
        }
        let id = |(hi, lo): (i64, i64)| InstanceId { hi, lo };
        Ok(Self {
            root: id(root.instance),
            sender: id(sender.instance),
            exchange: sender.exchange_id,
        })
    }
}

/// A built fragment the controller holds.
struct Owner<E: StepExecutor> {
    built: Mutex<Option<E::Built>>,
}

struct Member<E: StepExecutor> {
    /// Built and committed, and not yet used by the step that follows.
    parked: bool,
    owner: Option<Arc<Owner<E>>>,
    /// What the controller charges for the owner while it holds it.
    bytes: usize,
    leases: usize,
    /// A step of the controller is in flight on the owner.
    busy: bool,
    /// The sender's id on the edge.
    sender_id: u32,
    /// Nothing more is done with the fragment.
    finished: bool,
}

impl<E: StepExecutor> Member<E> {
    /// The owner, when nothing uses it.
    fn free(&mut self) -> Option<Arc<Owner<E>>> {
        if self.busy || self.leases > 0 {
            return None;
        }
        self.bytes = 0;
        self.owner.take()
    }
}

enum End {
    Live,
    Failed {
        cause: LakeOutcome,
        at: Instant,
    },
    /// It ended with success.
    Closed {
        at: Instant,
    },
}

enum Binder {
    Unbound,
    /// A first scanning member is being built with its own set.
    Provisional,
    Committed(Arc<StoreSetHandle>),
}

struct Stop {
    cause: LakeOutcome,
    root: Option<GroupRoot>,
}

struct Attempt<E: StepExecutor> {
    opened: Instant,
    /// When the first member arrived.
    arrived: Option<Instant>,
    /// The deadline of the query, when a member named one.
    deadline: Option<Instant>,
    graph: Option<Graph>,
    members: HashMap<InstanceId, Member<E>>,
    /// Fragments built through the admission of a scanning candidate alone.
    candidates: Vec<(Arc<Owner<E>>, usize)>,
    binder: Binder,
    end: End,
    result: Option<FragmentResult>,
    /// A stop may release the last owner before a dispatch has read its cause.
    pending_replies: usize,
    /// While this generation's reply is pending the sender leaves any ready rows to it.
    pending_root: Option<u64>,
    /// The right to complete the service's result, transferred at registration.
    registered_root: Option<GroupRoot>,
    /// The steps after both members are parked have a thread.
    claimed: bool,
    /// Members that are being translated or built.
    building: usize,
    accepted: usize,
}

impl<E: StepExecutor> Attempt<E> {
    fn new(opened: Instant) -> Self {
        Self {
            opened,
            arrived: None,
            deadline: None,
            graph: None,
            members: HashMap::new(),
            candidates: Vec::new(),
            binder: Binder::Unbound,
            end: End::Live,
            result: None,
            pending_replies: 0,
            pending_root: None,
            registered_root: None,
            claimed: false,
            building: 0,
            accepted: 0,
        }
    }

    /// What a member that arrives after the attempt ended is told.
    fn late(&self) -> Option<DispatchReply> {
        match &self.end {
            End::Live => None,
            End::Failed { cause, .. } => Some(DispatchReply::Refused(*cause)),
            End::Closed { .. } => Some(DispatchReply::Refused(failed(
                CnReason::GROUP_CLOSED,
                LakeOutcome::PHASE_VALIDATION,
            ))),
        }
    }

    fn cause(&self) -> Option<LakeOutcome> {
        match &self.end {
            End::Failed { cause, .. } => Some(*cause),
            _ => None,
        }
    }

    fn decide_reply(&mut self) -> Option<LakeOutcome> {
        self.pending_replies -= 1;
        self.cause()
    }

    /// Where a stop is observed: in the execution once a member is accepted, in the validation
    /// while one is built, and in the construction before that.
    fn origin(&self) -> u8 {
        if self.accepted > 0 {
            LakeOutcome::PHASE_EXECUTION
        } else if self.building > 0 {
            LakeOutcome::PHASE_VALIDATION
        } else {
            LakeOutcome::PHASE_CONSTRUCTION
        }
    }

    /// Only the first cause takes the notification and any registered result.
    fn latch(&mut self, cause: LakeOutcome, at: Instant) -> (Vec<Arc<Owner<E>>>, Option<Stop>) {
        let stop = if matches!(self.end, End::Live) {
            self.end = End::Failed { cause, at };
            self.result = None;
            Some(Stop {
                cause,
                root: self.registered_root.take(),
            })
        } else {
            None
        };
        (self.unused(), stop)
    }

    /// The fragments of an attempt that ended, or of members that are finished, that nothing
    /// uses.
    fn unused(&mut self) -> Vec<Arc<Owner<E>>> {
        let ended = !matches!(self.end, End::Live);
        let mut owners: Vec<_> = self
            .members
            .values_mut()
            .filter(|member| ended || member.finished)
            .filter_map(Member::free)
            .collect();
        if ended {
            owners.extend(self.candidates.drain(..).map(|(owner, _)| owner));
        }
        owners
    }

    fn holds(&self) -> bool {
        self.building > 0
            || self.pending_replies > 0
            || self.registered_root.is_some()
            || !self.candidates.is_empty()
            || self.members.values().any(|member| member.owner.is_some())
    }
}

struct EpochRange {
    next: u64,
    /// Outside this query's live range, including when its configured first epoch is zero.
    refusal: u64,
}

impl EpochRange {
    fn exhausted(&self) -> bool {
        self.next == self.refusal
    }
}

struct State<E: StepExecutor> {
    attempts: HashMap<AttemptId, Attempt<E>>,
    /// Outlives the retained attempts, so an old ticket cannot address a new generation.
    epochs: HashMap<(i64, i64), EpochRange>,
    /// What the fragments that are being built would weigh: reserved at their admission,
    /// under the lock, and given back when their build has ended.
    reserved: usize,
}

impl<E: StepExecutor> State<E> {
    fn is_exhausted_ticket(&self, id: AttemptId) -> bool {
        self.epochs
            .get(&(id.query_hi, id.query_lo))
            .is_some_and(|epochs| epochs.exhausted() && epochs.refusal == id.epoch)
    }
}

struct Inner<E: StepExecutor, C: Clock> {
    executor: E,
    clock: C,
    receipts: Arc<dyn ReceiptSource>,
    limits: ControllerLimits,
    here: SocketAddr,
    host: HostConfig,
    first_epoch: u64,
    translator: PlanTranslator,
    state: Mutex<State<E>>,
    /// Told when the binder of an attempt changes.
    bound: Condvar,
    accepted: Mutex<Vec<AcceptedHook>>,
    stopped: Mutex<Vec<StopHook>>,
}

/// The controller of the attempts that have two instances on this compute node.
pub struct QueryController<E: StepExecutor, C: Clock> {
    inner: Arc<Inner<E, C>>,
}

impl<E: StepExecutor, C: Clock> Clone for QueryController<E, C> {
    /// Another handle of the same controller.
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

/// A controller as the service of the compute node uses it, whatever its executor and clock.
pub(crate) trait GroupRoute: Send + Sync + std::fmt::Debug {
    /// Whether this query has a retained attempt or has exhausted its group tickets.
    fn routes_query(&self, query: (i64, i64)) -> bool;
    /// The ticket of a dispatch of `query`: see [`QueryController::attempt_of`].
    fn ticket(&self, query: (i64, i64)) -> AttemptId;
    fn dispatch(
        &self,
        attempt: AttemptId,
        params: &TExecPlanFragmentParams,
        root: Option<&GroupRoot>,
    ) -> DispatchReply;
    fn register_root(&self, attempt: AttemptId, root: GroupRoot) -> bool;
    fn finish_dispatch(
        &self,
        attempt: AttemptId,
        pending: Option<u64>,
        failure: Option<LakeOutcome>,
    ) -> Result<Option<(GroupRoot, FragmentResult)>, LakeOutcome>;
    fn tick(&self);
}

impl<E: StepExecutor + 'static, C: Clock + 'static> GroupRoute for QueryController<E, C> {
    fn routes_query(&self, query: (i64, i64)) -> bool {
        let state = self.inner.lock();
        state.epochs.get(&query).is_some_and(EpochRange::exhausted)
            || state
                .attempts
                .keys()
                .any(|t| (t.query_hi, t.query_lo) == query)
    }

    fn ticket(&self, query: (i64, i64)) -> AttemptId {
        self.attempt_of(query)
    }

    fn dispatch(
        &self,
        attempt: AttemptId,
        params: &TExecPlanFragmentParams,
        root: Option<&GroupRoot>,
    ) -> DispatchReply {
        self.dispatch_member(attempt, params, root)
    }

    fn register_root(&self, attempt: AttemptId, root: GroupRoot) -> bool {
        let mut state = self.inner.lock();
        let Some(found) = state.attempts.get_mut(&attempt) else {
            return false;
        };
        if found.pending_root != Some(root.generation) || found.registered_root.is_some() {
            return false;
        }
        found.registered_root = Some(root);
        true
    }

    /// Decide the outstanding reply under the same lock as a stop. A root still in
    /// handoff owns any ready rows; the sender never waits for that handoff.
    fn finish_dispatch(
        &self,
        attempt: AttemptId,
        pending: Option<u64>,
        failure: Option<LakeOutcome>,
    ) -> Result<Option<(GroupRoot, FragmentResult)>, LakeOutcome> {
        let lost = || lake_submit::unclassified(LakeOutcome::PHASE_EXECUTION);
        let mut state = self.inner.lock();
        let Some(found) = state.attempts.get_mut(&attempt) else {
            return Err(failure.unwrap_or_else(lost));
        };
        if let Some(generation) = pending {
            if found.pending_root != Some(generation) {
                return Err(failure.unwrap_or_else(lost));
            }
            found.pending_root = None;
        }
        let held = found.decide_reply();
        if let Some(cause) = failure
            && matches!(found.end, End::Live)
        {
            return Err(self.inner.fail_locked(state, attempt, cause));
        }
        if let Some(cause) = held.or(failure) {
            // A stop before registration had no result to take. An unwind after a
            // successful run must discard its rows rather than publish them.
            let root = found.registered_root.take();
            let rows = found.result.take();
            drop(state);
            drop(rows);
            if let Some(root) = root {
                root.end(Ended::Failed(cause));
            }
            return Err(cause);
        }
        if found.pending_root.is_some() || matches!(found.end, End::Live) {
            return Ok(None);
        }
        let Some(root) = found.registered_root.take() else {
            return Ok(None);
        };
        let Some(rows) = found.result.take() else {
            drop(state);
            let cause = lost();
            root.end(Ended::Failed(cause));
            return Err(cause);
        };
        Ok(Some((root, rows)))
    }

    fn tick(&self) {
        QueryController::tick(self);
    }
}

/// The controller of the attempts that have two fragment instances on this compute node, as
/// the compute node's service is given it.
#[derive(Clone, Debug)]
pub struct LakeGroup(pub(crate) Arc<dyn GroupRoute>);

impl LakeGroup {
    pub fn new<E: StepExecutor + 'static, C: Clock + 'static>(
        controller: QueryController<E, C>,
    ) -> Self {
        Self(Arc::new(controller))
    }

    /// Ends the attempts whose waits are over and drops the records whose retention is. The
    /// compute node calls it from time to time.
    pub fn tick(&self) {
        self.0.tick();
    }
}

/// A lease of a built fragment.
struct Use<E: StepExecutor + 'static, C: Clock + 'static> {
    inner: Arc<Inner<E, C>>,
    attempt: AttemptId,
    instance: InstanceId,
}

impl<E: StepExecutor + 'static, C: Clock + 'static> Drop for Use<E, C> {
    fn drop(&mut self) {
        let owners = {
            let mut state = self.inner.lock();
            let Some(attempt) = state.attempts.get_mut(&self.attempt) else {
                return;
            };
            if let Some(member) = attempt.members.get_mut(&self.instance) {
                member.leases = member.leases.saturating_sub(1);
            }
            attempt.unused()
        };
        let _ = self.inner.release(owners);
    }
}

impl<E: StepExecutor, C: Clock> Inner<E, C> {
    fn lock(&self) -> MutexGuard<'_, State<E>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn release_built(&self, built: E::Built) -> Result<(), LakeOutcome> {
        catch_unwind(AssertUnwindSafe(|| self.executor.release(built)))
            .map_err(|_| lake_submit::unclassified(LakeOutcome::PHASE_EXECUTION))
    }

    /// Give every owner back outside the lock, even if an earlier release unwound.
    fn release(&self, owners: Vec<Arc<Owner<E>>>) -> Result<(), LakeOutcome> {
        let mut released = Ok(());
        for owner in owners {
            let built = owner
                .built
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            if let Some(built) = built {
                released = released.and(self.release_built(built));
            }
        }
        released
    }

    /// Tells the stop of `attempt` with the cause that is latched: outside the lock.
    fn tell_stop(&self, attempt: AttemptId, stop: Stop) {
        if let Some(root) = stop.root {
            root.end(Ended::Failed(stop.cause));
        }
        let hooks = self
            .stopped
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        for hook in hooks {
            // An observer cannot interrupt the other notifications or owner release.
            let _ = catch_unwind(AssertUnwindSafe(|| hook(attempt, Some(stop.cause))));
        }
    }

    /// Latches `cause` for `attempt`, tells the stop when it is the first cause and releases
    /// what nothing uses. Returns the cause the attempt holds.
    fn fail(&self, attempt: AttemptId, cause: LakeOutcome) -> LakeOutcome {
        self.fail_locked(self.lock(), attempt, cause)
    }

    fn fail_locked(
        &self,
        mut state: MutexGuard<'_, State<E>>,
        attempt: AttemptId,
        cause: LakeOutcome,
    ) -> LakeOutcome {
        let Some(found) = state.attempts.get_mut(&attempt) else {
            return cause;
        };
        let (owners, stop) = found.latch(cause, self.clock.now());
        let held = found.cause().unwrap_or(cause);
        drop(state);
        self.bound.notify_all();
        if let Some(stop) = stop {
            self.tell_stop(attempt, stop);
        }
        let _ = self.release(owners);
        held
    }

    /// Runs one step on the fragments of `instances` unless the attempt has ended. They are
    /// in use for as long as it runs. An error is the cause the attempt holds afterwards.
    fn step<T>(
        &self,
        attempt: AttemptId,
        instances: &[InstanceId],
        work: impl FnOnce(&E, &[&E::Built]) -> Result<T, LakeOutcome>,
    ) -> Result<T, LakeOutcome> {
        let lost = || lake_submit::unclassified(LakeOutcome::PHASE_EXECUTION);
        let owners: Vec<Arc<Owner<E>>> = {
            let mut state = self.lock();
            let Some(found) = state.attempts.get_mut(&attempt) else {
                return Err(lost());
            };
            if let Some(cause) = found.cause() {
                return Err(cause);
            }
            let mut owners = Vec::with_capacity(instances.len());
            for instance in instances {
                match found.members.get(instance).and_then(|m| m.owner.clone()) {
                    Some(owner) => owners.push(owner),
                    None => return Err(lost()),
                }
            }
            for instance in instances {
                if let Some(member) = found.members.get_mut(instance) {
                    member.busy = true;
                    member.parked = false;
                }
            }
            owners
        };
        let done = {
            let guards: Vec<_> = owners
                .iter()
                .map(|owner| owner.built.lock().unwrap_or_else(PoisonError::into_inner))
                .collect();
            let built: Option<Vec<&E::Built>> = guards.iter().map(|guard| guard.as_ref()).collect();
            match built {
                // A step that unwinds is a member that failed without a cause of its own. The
                // attempt ends with that, and its fragments are still given back.
                Some(built) => catch_unwind(AssertUnwindSafe(|| work(&self.executor, &built)))
                    .unwrap_or_else(|_| {
                        Err(failed(CnReason::PEER_FAILURE, LakeOutcome::PHASE_EXECUTION))
                    }),
                None => Err(lost()),
            }
        };
        let (owners, stop, held) = {
            let mut state = self.lock();
            let Some(found) = state.attempts.get_mut(&attempt) else {
                return Err(lost());
            };
            for instance in instances {
                if let Some(member) = found.members.get_mut(instance) {
                    member.busy = false;
                }
            }
            // A step that failed is the first cause unless one is latched. What nothing uses
            // any more goes back to the executor, whichever way the step ended.
            let (freed, stop) = match &done {
                Err(cause) => found.latch(*cause, self.clock.now()),
                Ok(_) => (found.unused(), None),
            };
            (freed, stop, found.cause())
        };
        if let Some(stop) = stop {
            self.tell_stop(attempt, stop);
        }
        let released = self.release(owners);
        if let Some(cause) = held {
            return Err(cause);
        }
        released.map_err(|cause| self.fail(attempt, cause))?;
        done
    }

    /// A root reads its exchanges as streams. Only a scanning member needs a store set.
    fn submission(
        &self,
        attempt: AttemptId,
        instance: InstanceId,
        params: &TExecPlanFragmentParams,
        receipt: &AssignmentReceipt,
        role: Role,
    ) -> Result<Submission, LakeOutcome> {
        let key = AttemptKey {
            query_hi: attempt.query_hi,
            query_lo: attempt.query_lo,
            epoch: attempt.epoch,
        };
        let plan = match role {
            Role::Sender => self.translator.translate_fragment_with_receipt(
                params,
                &self.host,
                &key,
                Some(receipt),
            ),
            Role::Root => self
                .translator
                .translate_fragment_with_exchange_inputs_and_receipt(
                    params,
                    &exchange_inputs(params),
                    &self.host,
                    &key,
                    Some(receipt),
                ),
        }
        .map_err(|err| match err {
            TranslateError::Lake { outcome, .. } => outcome,
            _ => lake_submit::unclassified(LakeOutcome::PHASE_CONSTRUCTION),
        })?;
        let stores = if plan.lake_scans.is_empty() || plan.store_properties.is_empty() {
            None
        } else {
            if let Some(cause) = self.lock().attempts.get(&attempt).and_then(Attempt::cause) {
                return Err(cause);
            }
            let checked = StoreSetHandle::check(&plan.store_properties);
            Some(checked.map_err(|refusal| match refusal {
                lake_submit::SetRefusal::Invalid(_) => lake_submit::invalid_store(),
                lake_submit::SetRefusal::Failed(_) => {
                    lake_submit::unclassified(LakeOutcome::PHASE_CONSTRUCTION)
                }
            })?)
        };
        Ok(Submission {
            attempt,
            instance,
            plan: Arc::new(plan),
            stores,
        })
    }

    /// Admits one fragment: selects its set of stores, builds it and commits its acceptance.
    /// `slot` is the member the fragment is of; a candidate alone has none.
    fn admit(
        &self,
        submission: Submission,
        slot: Option<InstanceId>,
        root: Option<&GroupRoot>,
    ) -> Result<(), DispatchReply> {
        let (attempt, instance) = (submission.attempt, submission.instance);
        let refused = |cause| Err(DispatchReply::Refused(cause));
        let bytes = lake_submit::Queued::weight(&submission).unwrap_or(usize::MAX);
        // The first scanning member is admitted alone: a later one waits for what became of
        // its set, and is built with the set that was bound.
        let mut mine = false;
        let mut stores = None;
        if let Some(candidate) = submission.stores.clone() {
            let mut state = self.lock();
            loop {
                let Some(found) = state.attempts.get_mut(&attempt) else {
                    return refused(invalid());
                };
                if let Some(reply) = found.late() {
                    if slot.is_some() {
                        found.building -= 1;
                    }
                    return Err(reply);
                }
                match &found.binder {
                    Binder::Unbound => {
                        found.binder = Binder::Provisional;
                        mine = true;
                        stores = Some(candidate);
                        break;
                    }
                    Binder::Committed(owner) if owner.same_stores(&candidate) => {
                        stores = Some(Arc::clone(owner));
                        break;
                    }
                    Binder::Committed(_) => {
                        if slot.is_some() {
                            found.building -= 1;
                        }
                        return refused(self.fail_locked(
                            state,
                            attempt,
                            outcome(
                                LakeClassKind::Invalid,
                                CnReason::STORE_SET_MISMATCH,
                                LakeOutcome::PHASE_VALIDATION,
                            ),
                        ));
                    }
                    Binder::Provisional => {
                        state = self
                            .bound
                            .wait(state)
                            .unwrap_or_else(PoisonError::into_inner);
                    }
                }
            }
        }
        // What the controller would hold has room, before anything is built.
        {
            let mut state = self.lock();
            // With what the builds in flight would hold: two admissions cannot both take the
            // room that fits one.
            let held = usage_of(&state).parked_bytes.saturating_add(state.reserved);
            let over = held.saturating_add(bytes) > self.limits.parked_bytes;
            let Some(found) = state.attempts.get_mut(&attempt) else {
                return refused(invalid());
            };
            if let Some(reply) = found.late() {
                if slot.is_some() {
                    found.building -= 1;
                }
                return Err(reply);
            }
            if over {
                if slot.is_some() {
                    found.building -= 1;
                }
                if mine {
                    found.binder = Binder::Unbound;
                }
                let cause = lake_submit::process_limit(LakeOutcome::PHASE_CONSTRUCTION);
                return refused(self.fail_locked(state, attempt, cause));
            }
            if slot.is_none() {
                found.building += 1;
            }
            state.reserved = state.reserved.saturating_add(bytes);
        }
        let submission = Submission {
            stores: stores.clone(),
            ..submission
        };
        // A build that unwinds is a member that failed without a cause of its own.
        let built = catch_unwind(AssertUnwindSafe(|| self.executor.build(submission)))
            .unwrap_or_else(|_| {
                Err(failed(
                    CnReason::PEER_FAILURE,
                    LakeOutcome::PHASE_VALIDATION,
                ))
            });
        let mut state = self.lock();
        // The build has ended: its reservation goes, whatever became of it. A fragment that is
        // accepted below is counted as parked before the lock is released.
        state.reserved = state.reserved.saturating_sub(bytes);
        let Some(found) = state.attempts.get_mut(&attempt) else {
            drop(state);
            if let Ok(built) = built {
                let _ = self.release_built(built);
            }
            return refused(invalid());
        };
        found.building = found.building.saturating_sub(1);
        let built = match (built, found.late()) {
            (Ok(built), None) => built,
            // The attempt ended while the fragment was built: the fragment is given back, and
            // the member is told what a late member is told.
            (Ok(built), Some(reply)) => {
                if mine {
                    found.binder = Binder::Unbound;
                }
                drop(state);
                self.bound.notify_all();
                let _ = self.release_built(built);
                return Err(reply);
            }
            // A build that fails is the first cause unless one is latched.
            (Err(cause), _) => {
                if mine {
                    found.binder = Binder::Unbound;
                }
                return refused(self.fail_locked(state, attempt, cause));
            }
        };
        // Accepted: the fragment is the controller's, and the set of a first scanning member
        // is the attempt's.
        let owner = Arc::new(Owner {
            built: Mutex::new(Some(built)),
        });
        if mine && let Some(stores) = stores {
            found.binder = Binder::Committed(stores);
        }
        found.accepted += 1;
        match slot.and_then(|slot| found.members.get_mut(&slot)) {
            Some(member) => {
                member.owner = Some(owner);
                member.bytes = bytes;
                found.pending_replies += 1;
            }
            None => found.candidates.push((owner, bytes)),
        }
        if let Some(root) = root {
            // Lock order: controller then result store. No observer can run
            // between committing the build and marking its generation accepted.
            found.pending_root = Some(root.generation);
            root.accept();
        }
        drop(state);
        self.bound.notify_all();
        let hooks = self
            .accepted
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        for hook in hooks {
            if catch_unwind(AssertUnwindSafe(|| hook(attempt, instance))).is_err() {
                let cause = lake_submit::unclassified(LakeOutcome::PHASE_EXECUTION);
                return Err(DispatchReply::AcceptedFailure(self.fail(attempt, cause)));
            }
        }
        Ok(())
    }

    fn fail_unbuilt(&self, attempt: AttemptId, cause: LakeOutcome) -> LakeOutcome {
        let mut state = self.lock();
        if let Some(found) = state.attempts.get_mut(&attempt) {
            found.building -= 1;
        }
        self.fail_locked(state, attempt, cause)
    }

    fn finish_member(&self, attempt: AttemptId, instance: InstanceId) -> Result<(), LakeOutcome> {
        let owners = {
            let mut state = self.lock();
            let Some(found) = state.attempts.get_mut(&attempt) else {
                return Err(lake_submit::unclassified(LakeOutcome::PHASE_EXECUTION));
            };
            if let Some(cause) = found.cause() {
                return Err(cause);
            }
            if let Some(member) = found.members.get_mut(&instance) {
                member.finished = true;
            }
            found.unused()
        };
        self.release(owners)
            .map_err(|cause| self.fail(attempt, cause))
    }

    /// The steps of a member after its acceptance, and of the pair when this arrival
    /// completes it.
    fn drive(&self, attempt: AttemptId, instance: InstanceId, role: Role) -> DispatchReply {
        let after = DispatchReply::AcceptedFailure;
        // A sender runs inside its own dispatch: nothing else is needed for its progress.
        if role == Role::Sender {
            // Two steps: a step is not entered once the attempt has a cause, so a cause that is
            // latched while the member is prepared keeps its run from starting.
            let ran = self
                .step(attempt, &[instance], |executor, built| {
                    executor.prepare(built[0])
                })
                .and_then(|()| {
                    self.step(attempt, &[instance], |executor, built| {
                        executor.run(built[0])
                    })
                });
            if let Err(cause) = ran {
                return after(cause);
            }
        }
        // Parked. Whichever member finds the other parked takes the steps of the pair.
        let graph = {
            let mut state = self.lock();
            let Some(found) = state.attempts.get_mut(&attempt) else {
                return after(lake_submit::unclassified(LakeOutcome::PHASE_EXECUTION));
            };
            if let Some(cause) = found.cause() {
                return after(cause);
            }
            if let Some(member) = found.members.get_mut(&instance) {
                member.parked = true;
            }
            let Some(graph) = found.graph else {
                return DispatchReply::Accepted;
            };
            let parked =
                |id: &InstanceId| found.members.get(id).is_some_and(|member| member.parked);
            if found.claimed || !parked(&graph.root) || !parked(&graph.sender) {
                return DispatchReply::Accepted;
            }
            found.claimed = true;
            graph
        };
        let sender_id = {
            let state = self.lock();
            state
                .attempts
                .get(&attempt)
                .and_then(|found| found.members.get(&graph.sender))
                .map_or(0, |member| member.sender_id)
        };
        let stream = u64::try_from(graph.exchange.unwrap_or_default()).unwrap_or_default();
        // The sender's output goes into the root once, and the relay closes the sender.
        let relayed = self.step(attempt, &[graph.sender, graph.root], |executor, built| {
            executor.relay(built[0], stream, built[1], stream, sender_id)
        });
        if let Err(cause) = relayed {
            return after(cause);
        }
        if let Err(cause) = self.finish_member(attempt, graph.sender) {
            return after(cause);
        }
        if let Err(cause) = self.step(attempt, &[graph.root], |executor, built| {
            executor.run(built[0])
        }) {
            return after(cause);
        }
        let result = match self.step(attempt, &[graph.root], |executor, built| {
            executor.take_result(built[0])
        }) {
            Ok(result) => result,
            Err(cause) => return after(cause),
        };
        if let Err(cause) = self.finish_member(attempt, graph.root) {
            return after(cause);
        }
        // The attempt ends with success: its result waits for the fetch.
        let (owners, cause) = {
            let mut state = self.lock();
            let Some(found) = state.attempts.get_mut(&attempt) else {
                return after(lake_submit::unclassified(LakeOutcome::PHASE_EXECUTION));
            };
            if matches!(found.end, End::Live) {
                found.result = Some(result);
                found.end = End::Closed {
                    at: self.clock.now(),
                };
            }
            (found.unused(), found.cause())
        };
        let _ = self.release(owners);
        match cause {
            Some(cause) => after(cause),
            None => DispatchReply::Accepted,
        }
    }
}

/// The streams a root reads: one per exchange of its plan, with a name per column of the
/// exchange's input, by position.
fn exchange_inputs(params: &TExecPlanFragmentParams) -> Vec<ExchangeInput> {
    let slots = params
        .desc_tbl
        .as_ref()
        .and_then(|table| table.slot_descriptors.as_deref())
        .unwrap_or_default();
    let nodes = params
        .fragment
        .as_ref()
        .and_then(|fragment| fragment.plan.as_ref())
        .map(|plan| plan.nodes.as_slice())
        .unwrap_or_default();
    nodes
        .iter()
        .filter(|node| node.node_type == TPlanNodeType::EXCHANGE_NODE)
        .map(|node| {
            let tuples = node
                .exchange_node
                .as_ref()
                .map(|exchange| exchange.input_row_tuples.as_slice())
                .unwrap_or_default();
            let width = slots
                .iter()
                .filter(|slot| {
                    slot.is_materialized != Some(false)
                        && slot.parent.is_some_and(|parent| tuples.contains(&parent))
                })
                .count();
            ExchangeInput {
                node_id: node.node_id,
                stream_view: stream_view(node.node_id),
                names: (0..width).map(|column| format!("c{column}")).collect(),
            }
        })
        .collect()
}

fn usage_of<E: StepExecutor>(state: &State<E>) -> ControllerUsage {
    let mut usage = ControllerUsage::default();
    for attempt in state.attempts.values() {
        match attempt.end {
            End::Live => usage.live_attempts += 1,
            _ => usage.retained_terminal += 1,
        }
        for member in attempt.members.values() {
            if member.owner.is_some() {
                usage.parked_owners += 1;
                usage.parked_bytes = usage.parked_bytes.saturating_add(member.bytes);
            }
            usage.credits += member.leases + usize::from(member.busy);
        }
        usage.parked_owners += attempt.candidates.len();
        for (_, bytes) in &attempt.candidates {
            usage.parked_bytes = usage.parked_bytes.saturating_add(*bytes);
        }
    }
    usage
}

impl<E: StepExecutor + 'static, C: Clock + 'static> QueryController<E, C> {
    /// A controller for the compute node at `self_address`. Until [`with_host`] designates
    /// where scans may read, every scan of a lake table is refused as missing evidence.
    ///
    /// [`with_host`]: QueryController::with_host
    pub fn new(
        executor: E,
        clock: C,
        receipts: Arc<dyn ReceiptSource>,
        limits: ControllerLimits,
        self_address: SocketAddr,
    ) -> Self {
        Self {
            inner: Arc::new(Inner {
                executor,
                clock,
                receipts,
                limits,
                here: self_address,
                host: HostConfig::default(),
                first_epoch: 1,
                translator: PlanTranslator::new(),
                state: Mutex::new(State {
                    attempts: HashMap::new(),
                    epochs: HashMap::new(),
                    reserved: 0,
                }),
                bound: Condvar::new(),
                accepted: Mutex::new(Vec::new()),
                stopped: Mutex::new(Vec::new()),
            }),
        }
    }

    /// With what the host designates for this compute node, and the epoch of the first
    /// attempt of a query. For a controller that is not shared yet.
    pub fn with_host(mut self, host: HostConfig, first_epoch: u64) -> Self {
        if let Some(inner) = Arc::get_mut(&mut self.inner) {
            inner.host = host;
            inner.first_epoch = first_epoch;
        }
        self
    }

    /// Opens an attempt of `query`. On epoch exhaustion the returned ID addresses only a
    /// refusal, never a live or retained attempt.
    pub fn open_attempt(&self, query: (i64, i64)) -> AttemptId {
        self.open_locked(&mut self.inner.lock(), query)
    }

    fn open_locked(&self, state: &mut State<E>, query: (i64, i64)) -> AttemptId {
        let epochs = state.epochs.entry(query).or_insert_with(|| EpochRange {
            next: self.inner.first_epoch,
            refusal: self.inner.first_epoch.wrapping_sub(1),
        });
        let attempt = AttemptId {
            query_hi: query.0,
            query_lo: query.1,
            epoch: epochs.next,
        };
        if epochs.exhausted() {
            return attempt;
        }
        epochs.next = attempt.epoch.checked_add(1).unwrap_or(epochs.refusal);
        let now = self.inner.clock.now();
        let mut opened = Attempt::new(now);
        // An attempt beyond the bound is opened as one that has ended: its members are refused
        // and its fetch fails, and the attempts that were opened before it are not touched.
        if usage_of(state).live_attempts >= self.inner.limits.attempts {
            opened.end = End::Failed {
                cause: lake_submit::process_limit(LakeOutcome::PHASE_CONSTRUCTION),
                at: now,
            };
        }
        state.attempts.insert(attempt, opened);
        attempt
    }

    /// The ticket of a dispatch of `query` that carries no epoch: the newest attempt of the
    /// query whose record is kept, ended or not, and a new attempt when none is kept. A member
    /// that arrives late so gets what became of its attempt, and no new attempt takes the ids
    /// of one that a request under way could still address.
    pub fn attempt_of(&self, query: (i64, i64)) -> AttemptId {
        let mut state = self.inner.lock();
        let newest = state
            .attempts
            .keys()
            .filter(|known| (known.query_hi, known.query_lo) == query)
            .max_by_key(|known| known.epoch)
            .copied();
        newest.unwrap_or_else(|| self.open_locked(&mut state, query))
    }

    /// Whether a record of an attempt of `query` is kept, ended or not.
    pub fn knows(&self, query: (i64, i64)) -> bool {
        self.inner
            .lock()
            .attempts
            .keys()
            .any(|known| (known.query_hi, known.query_lo) == query)
    }

    /// Dispatches one fragment instance of `attempt`. It never waits for another instance.
    pub fn dispatch(&self, attempt: AttemptId, params: &TExecPlanFragmentParams) -> DispatchReply {
        let reply = self.dispatch_member(attempt, params, None);
        if !matches!(reply, DispatchReply::Refused(_))
            && let Some(cause) = self
                .inner
                .lock()
                .attempts
                .get_mut(&attempt)
                .and_then(Attempt::decide_reply)
        {
            return DispatchReply::AcceptedFailure(cause);
        }
        reply
    }

    fn dispatch_member(
        &self,
        attempt: AttemptId,
        params: &TExecPlanFragmentParams,
        root: Option<&GroupRoot>,
    ) -> DispatchReply {
        let inner = &self.inner;
        let refused = DispatchReply::Refused;
        let Some(exec) = params.params.as_ref() else {
            return refused(invalid());
        };
        if (exec.query_id.hi, exec.query_id.lo) != (attempt.query_hi, attempt.query_lo) {
            return refused(invalid());
        }
        let instance = InstanceId {
            hi: exec.fragment_instance_id.hi,
            lo: exec.fragment_instance_id.lo,
        };
        {
            let state = inner.lock();
            match state.attempts.get(&attempt) {
                None if state.is_exhausted_ticket(attempt) => {
                    return refused(lake_submit::process_limit(LakeOutcome::PHASE_CONSTRUCTION));
                }
                None => return refused(invalid()),
                Some(found) => {
                    if let Some(reply) = found.late() {
                        return reply;
                    }
                }
            }
        }
        // The members of the attempt come from its receipt.
        let receipt = catch_unwind(AssertUnwindSafe(|| {
            inner.receipts.receipt_for(&attempt, params)
        }));
        let Ok(receipt) = receipt else {
            let cause = lake_submit::unclassified(LakeOutcome::PHASE_CONSTRUCTION);
            return refused(inner.fail(attempt, cause));
        };
        let Some(receipt) = receipt else {
            return refused(outcome(
                LakeClassKind::Unsupported,
                CnReason::MISSING_EVIDENCE,
                LakeOutcome::PHASE_VALIDATION,
            ));
        };
        let graph = match Graph::of(&receipt, inner.here) {
            Ok(graph) => graph,
            Err(cause) => return refused(inner.fail(attempt, cause)),
        };
        let role = if instance == graph.root {
            Role::Root
        } else if instance == graph.sender {
            Role::Sender
        } else {
            return refused(invalid());
        };
        {
            let mut state = inner.lock();
            let Some(found) = state.attempts.get_mut(&attempt) else {
                return refused(invalid());
            };
            if let Some(reply) = found.late() {
                return reply;
            }
            // An instance arrives once, and both arrivals are of one graph.
            if found.members.contains_key(&instance)
                || found.graph.is_some_and(|known| known != graph)
            {
                return refused(invalid());
            }
            if let Some(root) = root
                && (role != Role::Root
                    || root.id != FragmentInstanceId::from(&exec.fragment_instance_id))
            {
                return refused(inner.fail_locked(state, attempt, invalid()));
            }
            let now = inner.clock.now();
            found.arrived.get_or_insert(now);
            let timeout = params
                .query_options
                .as_ref()
                .and_then(|options| options.query_timeout)
                .and_then(|seconds| u64::try_from(seconds).ok())
                .filter(|seconds| *seconds > 0);
            if let Some(seconds) = timeout {
                let at = now + Duration::from_secs(seconds);
                found.deadline = Some(found.deadline.map_or(at, |known| known.min(at)));
            }
            found.graph = Some(graph);
            found.building += 1;
            found.members.insert(
                instance,
                Member {
                    parked: false,
                    owner: None,
                    bytes: 0,
                    leases: 0,
                    busy: false,
                    sender_id: exec
                        .sender_id
                        .and_then(|id| u32::try_from(id).ok())
                        .unwrap_or(0),
                    finished: false,
                },
            );
        }
        let submission = catch_unwind(AssertUnwindSafe(|| {
            inner.submission(attempt, instance, params, &receipt, role)
        }))
        .unwrap_or_else(|_| Err(lake_submit::unclassified(LakeOutcome::PHASE_CONSTRUCTION)));
        let submission = match submission {
            Ok(submission) => submission,
            Err(cause) => return refused(inner.fail_unbuilt(attempt, cause)),
        };
        if let Err(reply) = inner.admit(submission, Some(instance), root) {
            return reply;
        }
        let driven = catch_unwind(AssertUnwindSafe(|| inner.drive(attempt, instance, role)));
        driven.unwrap_or_else(|_| {
            let cause = lake_submit::unclassified(LakeOutcome::PHASE_EXECUTION);
            DispatchReply::AcceptedFailure(inner.fail(attempt, cause))
        })
    }

    /// The result of `instance` in `attempt`, once: the rows of the root, or the cause the
    /// attempt failed with.
    pub fn fetch(&self, attempt: AttemptId, instance: InstanceId) -> FetchReply {
        let mut state = self.inner.lock();
        let Some(found) = state.attempts.get_mut(&attempt) else {
            return if state.is_exhausted_ticket(attempt) {
                FetchReply::Failed(lake_submit::process_limit(LakeOutcome::PHASE_CONSTRUCTION))
            } else {
                FetchReply::Unknown
            };
        };
        match &found.end {
            End::Live => FetchReply::NotReady,
            End::Failed { cause, .. } => FetchReply::Failed(*cause),
            End::Closed { .. } => {
                // The service, not a second controller fetch, owns these rows.
                if found.pending_root.is_some() || found.registered_root.is_some() {
                    return FetchReply::NotReady;
                }
                let root = found.graph.is_some_and(|graph| graph.root == instance);
                match found.result.take() {
                    Some(result) if root => FetchReply::Rows(result),
                    kept => {
                        found.result = kept;
                        FetchReply::Unknown
                    }
                }
            }
        }
    }

    /// As [`QueryController::fetch`] for a request that carries the instance alone. It is
    /// answered only when exactly one attempt holds the instance.
    pub fn fetch_wire(&self, finst_id: InstanceId) -> FetchReply {
        let attempt = {
            let state = self.inner.lock();
            let mut holders = state
                .attempts
                .iter()
                .filter(|(_, attempt)| attempt.members.contains_key(&finst_id));
            match (holders.next(), holders.next()) {
                (None, _) => return FetchReply::Unknown,
                (Some((attempt, _)), None) => *attempt,
                (Some(_), Some(_)) => return FetchReply::Ambiguous,
            }
        };
        self.fetch(attempt, finst_id)
    }

    /// Cancels `attempt`. A cause that is latched stays.
    pub fn cancel(&self, attempt: AttemptId) {
        let inner = &self.inner;
        let state = inner.lock();
        let cause = match state.attempts.get(&attempt) {
            Some(found) if matches!(found.end, End::Live) => outcome(
                LakeClassKind::Cancelled,
                CnReason::CANCELLED,
                found.origin(),
            ),
            _ => return,
        };
        inner.fail_locked(state, attempt, cause);
    }

    /// Ends the attempts whose waits are over and drops the records whose retention is.
    pub fn tick(&self) {
        let inner = &self.inner;
        let now = inner.clock.now();
        let mut ended = Vec::new();
        {
            let mut state = inner.lock();
            let limits = inner.limits;
            state.attempts.retain(|attempt, found| {
                let at = match &found.end {
                    End::Failed { at, .. } | End::Closed { at } => *at,
                    End::Live => {
                        let waited =
                            now.saturating_duration_since(found.arrived.unwrap_or(found.opened));
                        let arrived = |id: InstanceId| found.members.contains_key(&id);
                        let missing = match found.graph {
                            Some(graph) if !arrived(graph.sender) => Some(CnReason::MISSING_SENDER),
                            Some(graph) if !arrived(graph.root) => Some(CnReason::MISSING_ROOT),
                            Some(_) => None,
                            None => Some(CnReason::MISSING_ROOT),
                        };
                        let reason = if found.deadline.is_some_and(|deadline| now >= deadline) {
                            Some(CnReason::DEADLINE)
                        } else if waited > limits.member_wait {
                            missing
                        } else {
                            None
                        };
                        if let Some(reason) = reason {
                            let cause = failed(reason, found.origin());
                            let (owners, stop) = found.latch(cause, now);
                            if let Some(stop) = stop {
                                ended.push((*attempt, stop, owners));
                            }
                        }
                        return true;
                    }
                };
                found.holds() || now.saturating_duration_since(at) <= limits.terminal_retention
            });
        }
        if !ended.is_empty() {
            inner.bound.notify_all();
        }
        for (attempt, stop, owners) in ended {
            inner.tell_stop(attempt, stop);
            let _ = inner.release(owners);
        }
    }

    pub fn usage(&self) -> ControllerUsage {
        usage_of(&self.inner.lock())
    }

    /// The set of stores `attempt` is bound to: the set of its first scanning member, from
    /// its acceptance on.
    pub fn bound_store(&self, attempt: AttemptId) -> Option<Arc<StoreSetHandle>> {
        match &self.inner.lock().attempts.get(&attempt)?.binder {
            Binder::Committed(owner) => Some(Arc::clone(owner)),
            _ => None,
        }
    }

    /// `hook` is told of every acceptance, after it is committed and before the next step.
    pub fn on_accepted(&self, hook: Box<dyn Fn(AttemptId, InstanceId) + Send + Sync>) {
        self.inner
            .accepted
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Arc::from(hook));
    }

    /// `hook` is told when an attempt is stopped, with the cause that is latched by then.
    pub fn on_stop_notification(
        &self,
        hook: Box<dyn Fn(AttemptId, Option<LakeOutcome>) + Send + Sync>,
    ) {
        self.inner
            .stopped
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Arc::from(hook));
    }

    /// A use of the fragment the controller holds for `instance`: its release waits for it.
    pub fn lease_parked_output(
        &self,
        attempt: AttemptId,
        instance: InstanceId,
    ) -> Option<ParkedLease> {
        let mut state = self.inner.lock();
        let member = state
            .attempts
            .get_mut(&attempt)?
            .members
            .get_mut(&instance)?;
        member.owner.as_ref()?;
        member.leases += 1;
        Some(ParkedLease(Box::new(Use {
            inner: Arc::clone(&self.inner),
            attempt,
            instance,
        })))
    }

    /// Drives the admission of a first scanning member with `submission` alone: its set is
    /// selected, its fragment is built and its acceptance committed, as for a member.
    #[cfg(feature = "testing")]
    pub(crate) fn admit_candidate(&self, submission: Submission) -> DispatchReply {
        match self.inner.admit(submission, None, None) {
            Ok(()) => DispatchReply::Accepted,
            Err(reply) => reply,
        }
    }
}

impl<E: StepExecutor, C: Clock> std::fmt::Debug for QueryController<E, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueryController")
            .field("usage", &usage_of(&self.inner.lock()))
            .finish_non_exhaustive()
    }
}
