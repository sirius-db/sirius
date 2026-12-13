//! Seams for the tests of this crate's users, behind the feature `testing`: the real service
//! with an injected translation or with the host's settings for lake scans, and, with the
//! engine linked, the witness of one attempt on the engine's worker. A witness observes and
//! pauses; it decides no result.

use std::sync::Arc;

use starrocks_plan_translator::{TranslateError, TranslatedPlan};
use starrocks_thrift::internal_service::{TExecBatchPlanFragmentsParams, TExecPlanFragmentParams};

use crate::compute_node_service::SiriusComputeNodeService;
use crate::fragment_executor::FragmentExecutor;
use crate::lake_host::LakeHost;
use crate::lake_submit::{AttemptId, Completion, EngineCapability, InstanceId, Submission};
pub use crate::proto::starrocks::{PFetchDataResult, StatusPb};
use crate::query_controller::{Clock, DispatchReply, QueryController, StepExecutor};
use crate::result_store::FragmentInstanceId;

#[cfg(feature = "sirius-engine")]
pub use worker::{Witness, witness};
#[cfg(feature = "sirius-engine")]
pub(crate) use worker::{WitnessState, Witnesses};

/// Drives the admission of a first scanning member of an attempt with `submission` alone: its
/// set of stores is selected, its fragment is built and its acceptance is committed, as for a
/// member that arrives, without a second scanning member in the graph.
pub fn admit_scanning_candidate<E: StepExecutor + 'static, C: Clock + 'static>(
    controller: &QueryController<E, C>,
    submission: Submission,
) -> DispatchReply {
    controller.admit_candidate(submission)
}

/// A translation that stands in for the translator's.
pub type Translate =
    Box<dyn Fn(&TExecPlanFragmentParams) -> Result<TranslatedPlan, TranslateError> + Send + Sync>;

/// What the adapter's service handed on, in counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdapterCounters {
    /// Declarations placed in submissions.
    pub declarations_emitted: usize,
    /// Submissions handed to the executor's queue.
    pub enqueued: usize,
    /// Calls of the executor's `submit` that returned.
    pub submits: usize,
    /// Calls of the executor's `execute`.
    pub executes: usize,
}

/// Scheduling points around registration of a group root for later completion. Neither
/// callback holds a service or controller lock; both are inside the root's pending dispatch.
pub trait GroupRootHandoff: std::fmt::Debug + Send + Sync {
    fn before_register(&self, attempt: AttemptId, instance: InstanceId);
    fn after_register(&self, attempt: AttemptId, instance: InstanceId);
}

/// The real service with an injected translation: single dispatch, batch dispatch and fetch.
pub struct ServiceAdapter {
    service: SiriusComputeNodeService,
}

impl ServiceAdapter {
    /// A service that dispatches to `executor`, asks `capability` what the library speaks, and
    /// translates with `translate` instead of the translator. Its switch for declared scans is
    /// off, as a compute node's is by default.
    pub fn new(
        executor: Arc<dyn FragmentExecutor>,
        capability: Arc<dyn EngineCapability>,
        translate: Translate,
    ) -> Self {
        Self {
            service: SiriusComputeNodeService::for_tests(executor, capability, translate),
        }
    }

    /// A service that dispatches to `executor`, asks `capability` what the library speaks, and
    /// translates as a compute node does: with the translator, the ticket of each dispatch
    /// and the receipt `lake_host` has for it. Its switch for declared scans is off.
    pub fn with_lake_host(
        executor: Arc<dyn FragmentExecutor>,
        capability: Arc<dyn EngineCapability>,
        lake_host: LakeHost,
    ) -> Self {
        Self {
            service: SiriusComputeNodeService::with_engine(executor, capability, false, lake_host),
        }
    }

    /// As [`ServiceAdapter::with_lake_host`] with the switch for declared scans on, and with
    /// `controller` underneath for the attempts that have two instances on this node: the
    /// service a compute node runs for them, with its encoder and its store of results.
    pub fn with_controller<E: StepExecutor + 'static, C: Clock + 'static>(
        executor: Arc<dyn FragmentExecutor>,
        capability: Arc<dyn EngineCapability>,
        lake_host: LakeHost,
        controller: QueryController<E, C>,
    ) -> Self {
        Self {
            service: SiriusComputeNodeService::with_engine(executor, capability, true, lake_host)
                .with_group(Arc::new(controller)),
        }
    }

    /// Observes the handoff without supplying a dispatch reply or fetch result.
    pub fn observe_group_root(&mut self, observer: Arc<dyn GroupRootHandoff>) {
        self.service.observe_group_root(observer);
    }

    /// A single dispatch, and the status its reply carries.
    pub fn exec(&self, params: &TExecPlanFragmentParams) -> StatusPb {
        SiriusComputeNodeService::dispatch_status(self.service.process_fragment(params))
    }

    /// A batch dispatch — common and per-instance parameters — and the one status of its reply.
    pub fn exec_batch(&self, params: &TExecBatchPlanFragmentsParams) -> StatusPb {
        SiriusComputeNodeService::dispatch_status(self.service.process_batch(params))
    }

    /// The next packet of an instance's result: the reply and its attachment, which holds the
    /// rows. The adapter is where the reply ends, so the rows count as delivered.
    pub fn fetch(&self, finst_id: &InstanceId) -> (PFetchDataResult, Vec<u8>) {
        let (reply, attachment, delivery) = self
            .service
            .fetch_next(FragmentInstanceId::from_halves(finst_id.hi, finst_id.lo));
        if let Some(delivery) = delivery {
            delivery.settle(true);
        }
        (reply, attachment)
    }

    /// The typed result the service keeps for an instance with declared scans.
    pub fn disposition(&self, instance: &InstanceId) -> Option<Completion> {
        self.service.disposition(instance)
    }

    /// What the service handed on so far.
    pub fn counters(&self) -> AdapterCounters {
        self.service.counters()
    }

    /// Turns the service's switch for declared scans on or off.
    pub fn set_lake_enabled(&self, enabled: bool) {
        self.service.set_lake_enabled(enabled);
    }

    /// The encoder fails once for the next result of `instance`.
    pub fn fail_next_encoding(&self, instance: &InstanceId) {
        self.service
            .fail_next_encoding(FragmentInstanceId::from_halves(instance.hi, instance.lo));
    }
}

#[cfg(feature = "sirius-engine")]
mod worker {
    use std::collections::HashMap;
    use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};

    use starrocks_plan_translator::LakeOutcome;

    use crate::engine::SiriusEngine;
    use crate::lake_submit::{AttemptId, Stage, StoreSetHandle};

    #[derive(Debug, Default)]
    struct Seen {
        stage: Option<Stage>,
        hold: Option<Stage>,
        terminal: Option<Result<(), LakeOutcome>>,
        bound: Option<Arc<StoreSetHandle>>,
        factory_calls: usize,
        fail_build_commit: bool,
        fail_run_commit: bool,
    }

    /// What the worker tells of one attempt, and what a test asks of it.
    #[derive(Debug, Default)]
    pub(crate) struct WitnessState {
        seen: Mutex<Seen>,
        changed: Condvar,
    }

    impl WitnessState {
        fn seen(&self) -> std::sync::MutexGuard<'_, Seen> {
            self.seen.lock().unwrap_or_else(PoisonError::into_inner)
        }

        pub(crate) fn reached(&self, stage: Stage) {
            self.seen().stage = Some(stage);
        }

        pub(crate) fn wait_before(&self, stage: Stage) {
            let mut seen = self.seen();
            while seen.hold == Some(stage) {
                seen = self
                    .changed
                    .wait(seen)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }

        pub(crate) fn bound(&self, stores: &Arc<StoreSetHandle>) {
            self.seen().bound = Some(Arc::clone(stores));
        }

        pub(crate) fn finished(&self, result: Result<(), LakeOutcome>) {
            self.seen().terminal = Some(result);
        }

        pub(crate) fn factory_calls(&self, calls: usize) {
            self.seen().factory_calls += calls;
        }

        pub(crate) fn take_fail_build_commit(&self) -> bool {
            std::mem::take(&mut self.seen().fail_build_commit)
        }

        pub(crate) fn take_fail_run_commit(&self) -> bool {
            std::mem::take(&mut self.seen().fail_run_commit)
        }
    }

    /// The witnesses tests hold of an engine's attempts, by attempt. A test may take one
    /// before the attempt is submitted. The engine keeps none alive: a witness, and the set of
    /// stores it saw, goes when the test and the worker let go of it.
    #[derive(Debug, Default)]
    pub(crate) struct Witnesses {
        by_attempt: Mutex<HashMap<AttemptId, Weak<WitnessState>>>,
    }

    impl Witnesses {
        /// The witness of `attempt`, made when no test holds one yet.
        pub(crate) fn of(&self, attempt: &AttemptId) -> Arc<WitnessState> {
            let mut by_attempt = self
                .by_attempt
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            by_attempt.retain(|_, witness| witness.strong_count() > 0);
            if let Some(held) = by_attempt.get(attempt).and_then(Weak::upgrade) {
                return held;
            }
            let witness = Arc::new(WitnessState::default());
            by_attempt.insert(*attempt, Arc::downgrade(&witness));
            witness
        }

        /// The witness a test holds of `attempt`.
        pub(crate) fn held(&self, attempt: &AttemptId) -> Option<Arc<WitnessState>> {
            self.by_attempt
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(attempt)
                .and_then(Weak::upgrade)
        }
    }

    /// The witness of one attempt on the engine's worker.
    #[derive(Debug)]
    pub struct Witness(Arc<WitnessState>);

    /// The witness of `attempt` on `engine`, whether or not the attempt was submitted yet.
    pub fn witness(engine: &SiriusEngine, attempt: &AttemptId) -> Witness {
        Witness(engine.witnesses().of(attempt))
    }

    impl Witness {
        /// The last stage the attempt reached.
        pub fn stage(&self) -> Option<Stage> {
            self.0.seen().stage
        }

        /// The worker waits before the attempt enters `stage`, until [`Witness::release`].
        pub fn hold_before(&self, stage: Stage) {
            self.0.seen().hold = Some(stage);
        }

        /// Ends a hold. Without a hold it does nothing.
        pub fn release(&self) {
            self.0.seen().hold = None;
            self.0.changed.notify_all();
        }

        /// How the worker ended the attempt: its typed result.
        pub fn terminal(&self) -> Option<Result<(), LakeOutcome>> {
            self.0.seen().terminal
        }

        /// The set the worker bound for the attempt.
        pub fn bound_store(&self) -> Option<Arc<StoreSetHandle>> {
            self.0.seen().bound.clone()
        }

        /// How often the store factory ran on the worker during the attempt.
        pub fn factory_calls_on_worker(&self) -> usize {
            self.0.seen().factory_calls
        }

        /// The commit of the attempt's build fails.
        pub fn fail_next_build_commit(&self) {
            self.0.seen().fail_build_commit = true;
        }

        /// The commit of the attempt's run fails.
        pub fn fail_next_run_commit(&self) {
            self.0.seen().fail_run_commit = true;
        }
    }
}
