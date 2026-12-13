//! GPU-backed fragment executor: owns the Sirius engine on a dedicated thread.
//!
//! [`sirius_ffi::SiriusContext`] is `!Send`/`!Sync` and the engine serializes queries through a single
//! process-global context, so the context is created, used, and dropped on one dedicated thread.
//! [`SiriusEngine`] talks to that thread over channels — which are `Send`/`Sync` and carry only
//! owned data (`Vec<u8>` in, `Vec<RecordBatch>` out) — so it satisfies `dyn FragmentExecutor:
//! Send + Sync` without ever moving the context across threads.
//!
//! The seam is synchronous (see [`FragmentExecutor`]): `execute()` blocks the caller until the
//! engine thread returns the result. `exec_plan_fragment` runs it on a `spawn_blocking` worker, so
//! the BRPC current-thread runtime stays free to serve `fetch_data`, connection cleanup, and
//! shutdown cancellation while a query runs. The single-fragment limitations are elsewhere: the
//! whole result is materialized before dispatch returns, and the single process-global context
//! serializes queries — both lifted by the streaming evolution.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use arrow_array::RecordBatch;
use sirius_ffi::{LakeCallError, SiriusContext};
use starrocks_plan_translator::{
    LakeClassKind, LakeDeleteKindKind, LakeMissingKind, LakeOutcome, LakeProfileKind, LakeRanges,
    LakeScanDecl, LakeTypeKind, LakeVisibilityKind, ReasonCode, TranslatedPlan,
};
use tracing::info;

use crate::fragment_executor::{FragmentExecutor, FragmentResult};
use crate::lake_submit::{
    self, AttemptId, Completion, EngineCapability, Ledger, QueueLimits, QueueUsage, Reservation,
    Stage, StoreSetHandle, Submission, SubmissionObserver, Unobserved,
};

/// One execution request handed to the engine thread.
struct ExecuteRequest {
    /// Serialized Substrait plan bytes.
    plan: Vec<u8>,
    /// Channel the engine thread sends the result (or a flattened error) back on.
    respond: Sender<Result<Vec<RecordBatch>, String>>,
}

/// A plan with declared scans for the engine thread, with its share of the queue.
struct SubmitRequest {
    /// The submission as the queue keeps it: its plan is encoded.
    queued: lake_submit::Queued,
    reserved: Reservation,
    watch: Watch,
    /// Told when the submission is accepted.
    observer: Arc<dyn SubmissionObserver>,
    /// Set when the submission is accepted: its caller reads it when the worker is gone.
    accepted: Arc<AtomicBool>,
    respond: Sender<Completion>,
}

/// The test witness of one attempt, when a test holds one. Without the feature `testing` it is
/// empty and every call on it does nothing: it observes and pauses, and decides no result.
struct Watch {
    #[cfg(feature = "testing")]
    state: Option<Arc<crate::testing::WitnessState>>,
}

impl Watch {
    /// The attempt reached `stage`.
    fn reached(&self, _stage: Stage) {
        #[cfg(feature = "testing")]
        if let Some(state) = &self.state {
            state.reached(_stage);
        }
    }

    /// Waits while a test holds the attempt before `stage`.
    fn before(&self, _stage: Stage) {
        #[cfg(feature = "testing")]
        if let Some(state) = &self.state {
            state.wait_before(_stage);
        }
    }

    /// The set the worker bound.
    fn bound(&self, _stores: &Arc<StoreSetHandle>) {
        #[cfg(feature = "testing")]
        if let Some(state) = &self.state {
            state.bound(_stores);
        }
    }

    /// How the worker ended the attempt, and how often the store factory ran on the worker
    /// meanwhile.
    fn finished(&self, _completion: &Completion, _factory_calls: usize) {
        #[cfg(feature = "testing")]
        if let Some(state) = &self.state {
            state.factory_calls(_factory_calls);
            state.finished(match _completion {
                Completion::Done(_) => Ok(()),
                Completion::Refused(outcome) | Completion::AcceptedFailure(outcome) => {
                    Err(*outcome)
                }
            });
        }
    }

    /// Whether a test asked for the commit of this attempt's build to fail.
    #[cfg(feature = "testing")]
    fn take_fail_build_commit(&self) -> bool {
        self.state
            .as_ref()
            .is_some_and(|state| state.take_fail_build_commit())
    }

    /// Whether a test asked for the commit of this attempt's run to fail.
    #[cfg(feature = "testing")]
    fn take_fail_run_commit(&self) -> bool {
        self.state
            .as_ref()
            .is_some_and(|state| state.take_fail_run_commit())
    }
}

/// What the engine thread is asked to do.
enum Request {
    Execute(ExecuteRequest),
    Submit(SubmitRequest),
    /// An empty fragment of the engine's context. The context stays on the engine thread; a
    /// fragment keeps the engine alive and may be used from another thread.
    Fragment(Sender<Result<sirius_ffi::Fragment, String>>),
}

/// GPU-backed [`FragmentExecutor`] running plans on an embedded Sirius engine.
///
/// The engine context lives on a dedicated thread; this handle forwards plans to it and waits for
/// the result. Dropping it closes the request channel, which ends the thread and tears the context
/// down (joined for an ordered teardown).
#[derive(Debug)]
pub struct SiriusEngine {
    /// Sender to the engine thread. `Mutex<Option<..>>` makes the `!Sync` sender shareable and
    /// lets `Drop` close the channel before joining; sends are brief (the thread serializes work).
    requests: Mutex<Option<Sender<Request>>>,
    /// Engine thread handle, taken and joined on drop.
    thread: Mutex<Option<JoinHandle<()>>>,
    /// What the engine holds on behalf of submissions, against its bounds.
    ledger: Arc<Ledger>,
    /// Whether the engine has declared scans turned on: read once, when it came up.
    lake_enabled: bool,
    /// The witnesses of the attempts tests watch.
    #[cfg(feature = "testing")]
    witnesses: Arc<crate::testing::Witnesses>,
}

impl SiriusEngine {
    /// Brings up the engine on a dedicated thread (fail-fast) and returns a handle.
    ///
    /// Blocks until the context is initialized — or bring-up fails — so a bad config or GPU
    /// failure surfaces here, before any RPC is served. `config` is the optional Sirius YAML path
    /// (built-in defaults when `None`).
    pub fn start(config: Option<PathBuf>) -> Result<Self, String> {
        Self::start_with_limits(config, QueueLimits::default())
    }

    /// As [`SiriusEngine::start`], with the bounds of what the engine holds on behalf of
    /// submissions.
    pub fn start_with_limits(config: Option<PathBuf>, limits: QueueLimits) -> Result<Self, String> {
        let (request_tx, request_rx) = channel::<Request>();
        let (ready_tx, ready_rx) = channel::<Result<bool, String>>();
        let ledger = Ledger::new(limits);
        let worker_ledger = Arc::clone(&ledger);
        let thread = std::thread::Builder::new()
            .name("sirius-engine".to_string())
            .spawn(move || engine_thread(config, request_rx, ready_tx, worker_ledger))
            .map_err(|err| format!("failed to spawn sirius-engine thread: {err}"))?;
        match ready_rx.recv() {
            Ok(Ok(lake_enabled)) => Ok(Self {
                requests: Mutex::new(Some(request_tx)),
                thread: Mutex::new(Some(thread)),
                ledger,
                lake_enabled,
                #[cfg(feature = "testing")]
                witnesses: Arc::default(),
            }),
            Ok(Err(err)) => Err(err),
            Err(_) => Err("sirius-engine thread exited during bring-up".to_string()),
        }
    }
}

/// Engine-thread body: bring up the context, signal readiness, then serve requests until the
/// request channel closes. The context is dropped here, on this thread, when the loop ends.
fn engine_thread(
    config: Option<PathBuf>,
    requests: Receiver<Request>,
    ready: Sender<Result<bool, String>>,
    ledger: Arc<Ledger>,
) {
    let mut context = match build_context(config) {
        Ok(context) => {
            // A send error means the caller is already gone; nothing to serve.
            if ready.send(Ok(lake_enabled(&context))).is_err() {
                return;
            }
            context
        }
        Err(err) => {
            let _ = ready.send(Err(err));
            return;
        }
    };
    info!(
        lake_abi = ?sirius_ffi::lake_abi_version_if_present(),
        "sirius-engine thread ready"
    );
    // One query at a time until the handle (and its sender) is dropped.
    while let Ok(request) = requests.recv() {
        match request {
            Request::Execute(request) => {
                // `execute_substrait` drains the Arrow stream and drops the context-referencing
                // wrapper here, on the engine thread, returning owned batches whose buffers are
                // released via their own Arrow C release callbacks — independent of the context.
                // So the batches are safe to send to, and drop on, the caller's thread.
                let result = context
                    .execute_substrait(&request.plan)
                    .map_err(|err| err.to_string());
                // Ignore a send error: the waiting fragment may have been dropped/cancelled.
                let _ = request.respond.send(result);
            }
            Request::Fragment(respond) => {
                // A caller that is gone drops the fragment it is sent.
                let _ = respond.send(context.fragment().map_err(|err| err.to_string()));
            }
            Request::Submit(request) => {
                #[cfg(feature = "testing")]
                let factory_calls = lake_submit::factory_calls_on_this_thread();
                let completion = run_submission(&context, &ledger, &request);
                #[cfg(feature = "testing")]
                let factory_calls = lake_submit::factory_calls_on_this_thread() - factory_calls;
                #[cfg(not(feature = "testing"))]
                let factory_calls = 0;
                request.watch.finished(&completion, factory_calls);
                request.watch.before(Stage::Delivered);
                // The submission is no longer worked on: what the queue kept of it goes, then
                // its share, both before its completion is handed back. A result keeps a share
                // of its own until it is dropped.
                drop(request.queued);
                drop(request.reserved);
                let done = matches!(completion, Completion::Done(_));
                // A caller that is gone drops the completion, and with it the result's share.
                if request.respond.send(completion).is_ok() && done {
                    request.watch.reached(Stage::Delivered);
                }
            }
        }
    }
    info!("sirius-engine thread shutting down");
}

/// Whether the engine has declared scans turned on. A library without the lake-scan interface
/// is not asked: none of its lake functions exists. One that has it refuses every declaring
/// call as `lake_disabled` while the setting is off, so a scan without files is declared on a
/// fragment that is then dropped.
fn lake_enabled(context: &SiriusContext) -> bool {
    if sirius_ffi::lake_abi_version_if_present() != Some(lake_submit::LAKE_ABI) {
        return false;
    }
    let Ok(mut fragment) = context.fragment() else {
        return false;
    };
    let scan = sirius_ffi::LakeScan {
        profile: sirius_ffi::LakeProfile::ParquetFiles,
        profile_version: 1,
        selector: String::new(),
        label: String::new(),
        columns: vec![sirius_ffi::LakeColumn {
            name: "c".to_string(),
            ty: sirius_ffi::LakeType::BigInt,
            nullable: true,
            field_id: None,
            missing: sirius_ffi::LakeMissing::Required,
        }],
        delete_files: Vec::new(),
        files: Vec::new(),
    };
    !matches!(
        fragment.declare_scan(0, &scan),
        Err(LakeCallError::Outcome(outcome)) if outcome.reason.0 == lake_submit::ENGINE_LAKE_DISABLED
    )
}

/// Brings up a [`SiriusContext`] from an optional config path (built-in defaults when `None`).
fn build_context(config: Option<PathBuf>) -> Result<SiriusContext, String> {
    let context = match config {
        Some(path) => SiriusContext::from_config_file(&path),
        None => SiriusContext::new(),
    }
    .map_err(|err| format!("failed to bring up Sirius engine: {err}"))?;
    info!("Sirius engine context created");
    Ok(context)
}

/// The outcome a failed call of a submission carries: the engine's triple as it was reported,
/// or, for a failure the engine did not classify, the executor's in the phase of the call.
fn outcome_of(err: &LakeCallError, phase: u8) -> LakeOutcome {
    match err {
        LakeCallError::Outcome(outcome) => LakeOutcome {
            class: LakeClassKind::from_engine(outcome.class.number()),
            reason: ReasonCode::Engine(outcome.reason.0),
            phase: outcome.phase.number(),
        },
        LakeCallError::Other(_) => lake_submit::unclassified(phase),
    }
}

/// A declaration as the engine takes it. The kinds correspond by name.
fn engine_scan(scan: &LakeScanDecl) -> sirius_ffi::LakeScan {
    let version = |etag: &Option<String>| {
        etag.as_ref().map(|value| sirius_ffi::LakeVersion {
            kind: sirius_ffi::LakeVersionKind::StrongEtag,
            value: value.clone(),
        })
    };
    sirius_ffi::LakeScan {
        profile: match scan.profile {
            LakeProfileKind::ParquetFiles => sirius_ffi::LakeProfile::ParquetFiles,
            LakeProfileKind::Iceberg => sirius_ffi::LakeProfile::Iceberg,
        },
        profile_version: 1,
        selector: String::new(),
        label: String::new(),
        columns: scan
            .columns
            .iter()
            .map(|column| sirius_ffi::LakeColumn {
                name: column.name.clone(),
                ty: match column.ty {
                    LakeTypeKind::Boolean => sirius_ffi::LakeType::Boolean,
                    LakeTypeKind::TinyInt => sirius_ffi::LakeType::TinyInt,
                    LakeTypeKind::SmallInt => sirius_ffi::LakeType::SmallInt,
                    LakeTypeKind::Integer => sirius_ffi::LakeType::Integer,
                    LakeTypeKind::BigInt => sirius_ffi::LakeType::BigInt,
                    LakeTypeKind::UTinyInt => sirius_ffi::LakeType::UTinyInt,
                    LakeTypeKind::USmallInt => sirius_ffi::LakeType::USmallInt,
                    LakeTypeKind::UInteger => sirius_ffi::LakeType::UInteger,
                    LakeTypeKind::UBigInt => sirius_ffi::LakeType::UBigInt,
                    LakeTypeKind::Float => sirius_ffi::LakeType::Float,
                    LakeTypeKind::Double => sirius_ffi::LakeType::Double,
                    LakeTypeKind::Varchar => sirius_ffi::LakeType::Varchar,
                },
                nullable: column.nullable,
                field_id: column.field_id,
                missing: match column.missing {
                    LakeMissingKind::Required => sirius_ffi::LakeMissing::Required,
                    LakeMissingKind::NullIfAbsent => sirius_ffi::LakeMissing::NullIfAbsent,
                },
            })
            .collect(),
        delete_files: scan
            .delete_files
            .iter()
            .map(|file| sirius_ffi::LakeDeleteFile {
                kind: match file.kind {
                    LakeDeleteKindKind::Position => sirius_ffi::LakeDeleteKind::Position,
                    LakeDeleteKindKind::Equality => sirius_ffi::LakeDeleteKind::Equality,
                    LakeDeleteKindKind::DeletionVector => {
                        sirius_ffi::LakeDeleteKind::DeletionVector
                    }
                },
                location: file.location.clone(),
                size: file.size,
                version: version(&file.strong_etag),
            })
            .collect(),
        files: scan
            .files
            .iter()
            .map(|file| sirius_ffi::LakeFile {
                location: file.location.clone(),
                size: file.size,
                version: version(&file.strong_etag),
                ranges: match &file.ranges {
                    LakeRanges::Whole => None,
                    LakeRanges::Ranged(list) => Some(list.clone()),
                },
                row_count: file.row_count,
                delete_key: file.delete_key.clone(),
                visibility: match file.visibility {
                    LakeVisibilityKind::NotDeclared => sirius_ffi::LakeVisibility::NotDeclared,
                    LakeVisibilityKind::ProvedEmpty => sirius_ffi::LakeVisibility::ProvedEmpty,
                    LakeVisibilityKind::Listed => sirius_ffi::LakeVisibility::Listed,
                },
                deletes: file.deletes.clone(),
            })
            .collect(),
    }
}

/// Runs one submission on the engine thread. It is accepted when the build of its fragment is
/// committed: a failure before that is a refusal, a failure after it the failure of an accepted
/// submission. Both carry the outcome as the engine reported it.
fn run_submission(
    context: &SiriusContext,
    ledger: &Arc<Ledger>,
    request: &SubmitRequest,
) -> Completion {
    use LakeOutcome as Phase;
    let (queued, watch) = (&request.queued, &request.watch);
    let mut fragment = match context.fragment() {
        Ok(fragment) => fragment,
        Err(_) => return Completion::Refused(lake_submit::unclassified(Phase::PHASE_CONSTRUCTION)),
    };
    for scan in &queued.scans {
        if let Err(err) = fragment.declare_scan(scan.scan_id, &engine_scan(scan)) {
            return Completion::Refused(outcome_of(&err, Phase::PHASE_CONSTRUCTION));
        }
    }
    // The worker uses the set it was given: nothing is checked again here.
    if let Some(stores) = &queued.stores {
        if let Err(err) = fragment.bind_object_stores(stores.engine_set()) {
            return Completion::Refused(outcome_of(&err, Phase::PHASE_CONSTRUCTION));
        }
        watch.bound(stores);
    }
    watch.before(Stage::BuildCommitted);
    // A fragment that is built and has not run has its share before it is built.
    let Some(built) = ledger.reserve_built() else {
        return Completion::Refused(lake_submit::process_limit(Phase::PHASE_VALIDATION));
    };
    #[cfg(feature = "testing")]
    let fault = watch.take_fail_build_commit();
    #[cfg(feature = "testing")]
    if fault {
        sirius_ffi::testing::fail_next_build_commit(context);
    }
    let built_fragment = fragment.build_typed(&queued.plan);
    // A fault that this build did not reach is not left for the next one.
    #[cfg(feature = "testing")]
    if fault {
        sirius_ffi::testing::clear_build_commit_fault(context);
    }
    if let Err(err) = built_fragment {
        return Completion::Refused(outcome_of(&err, Phase::PHASE_VALIDATION));
    }
    // Accepted: told before the fragment is prepared or run.
    request.accepted.store(true, Ordering::Release);
    request
        .observer
        .accepted(&queued.attempt, &queued.instance, queued.stores.as_ref());
    watch.reached(Stage::BuildCommitted);
    if let Err(err) = fragment.prepare() {
        return Completion::AcceptedFailure(outcome_of(&err, Phase::PHASE_PREPARATION));
    }
    watch.reached(Stage::Prepared);
    watch.before(Stage::Ran);
    #[cfg(feature = "testing")]
    if watch.take_fail_run_commit() {
        sirius_ffi::testing::fail_next_run_commit(&mut fragment);
    }
    let ran = fragment.run_typed();
    drop(built);
    if let Err(err) = ran {
        return Completion::AcceptedFailure(outcome_of(&err, Phase::PHASE_EXECUTION));
    }
    let result = match fragment.result_to_arrow_typed() {
        Ok(result) => result,
        Err(err) => {
            return Completion::AcceptedFailure(outcome_of(&err, Phase::PHASE_EXECUTION));
        }
    };
    // The result waits to be delivered: it has its share until it is dropped.
    let bytes = result
        .batches
        .iter()
        .map(RecordBatch::get_array_memory_size)
        .sum();
    let Some(parked) = ledger.reserve_parked(bytes) else {
        return Completion::AcceptedFailure(lake_submit::process_limit(Phase::PHASE_EXECUTION));
    };
    let mut done = FragmentResult::new(result.batches);
    done.parked = Some(Arc::new(parked));
    watch.reached(Stage::Ran);
    Completion::Done(done)
}

impl EngineCapability for SiriusEngine {
    /// The version the library reports, when it has the lake-scan interface. The symbol is
    /// looked up when it is asked for: a library without it still loads.
    fn lake_abi(&self) -> Option<u32> {
        sirius_ffi::lake_abi_version_if_present()
    }

    fn lake_enabled(&self) -> bool {
        self.lake_enabled
    }
}

impl SiriusEngine {
    /// The witness of `attempt`, when the feature `testing` is on and a test holds one.
    fn watch(&self, _attempt: &AttemptId) -> Watch {
        Watch {
            #[cfg(feature = "testing")]
            state: self.witnesses.held(_attempt),
        }
    }

    /// The witnesses of this engine's attempts.
    #[cfg(feature = "testing")]
    pub(crate) fn witnesses(&self) -> &Arc<crate::testing::Witnesses> {
        &self.witnesses
    }

    fn send(&self, request: Request) -> Result<(), String> {
        self.requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .ok_or_else(|| "sirius-engine is shutting down".to_string())?
            .send(request)
            .map_err(|_| "sirius-engine thread is not running".to_string())
    }
}

impl FragmentExecutor for SiriusEngine {
    fn submit(&self, submission: Submission) -> Completion {
        self.submit_observed(submission, Arc::new(Unobserved))
    }

    fn submit_observed(
        &self,
        submission: Submission,
        observer: Arc<dyn SubmissionObserver>,
    ) -> Completion {
        let construction = LakeOutcome::PHASE_CONSTRUCTION;
        // Without the lake-scan interface in the library, or with the engine's own setting off,
        // nothing is declared: the worker is not asked, whoever calls.
        if !self.lake_enabled {
            return Completion::Refused(lake_submit::lake_disabled());
        }
        // A submission has a share of the queue for everything the queue keeps of it, before
        // any of it is made. One that weighs more than the queue may hold is refused here, not
        // by the engine.
        let reserved = lake_submit::Queued::weight(&submission)
            .and_then(|weight| self.ledger.reserve_submission(weight));
        let Some(reserved) = reserved else {
            return Completion::Refused(lake_submit::process_limit(construction));
        };
        // The engine works on one submission at a time, so a further one cannot be built or
        // have a result while those bounds are reached: it is refused here, not when its turn
        // comes.
        if self.ledger.built_full() || self.ledger.parked_full() {
            return Completion::Refused(lake_submit::process_limit(construction));
        }
        let watch = self.watch(&submission.attempt);
        watch.reached(Stage::Admitted);
        let (attempt, instance) = (submission.attempt, submission.instance);
        let accepted = Arc::new(AtomicBool::new(false));
        let (respond_tx, respond_rx) = channel();
        let request = Request::Submit(SubmitRequest {
            // The queue keeps the plan encoded: the decoded plan is let go before the enqueue.
            queued: lake_submit::Queued::of(submission),
            reserved,
            watch,
            observer: Arc::clone(&observer),
            accepted: Arc::clone(&accepted),
            respond: respond_tx,
        });
        if self.send(request).is_err() {
            return Completion::Refused(lake_submit::unclassified(construction));
        }
        observer.admitted(&attempt, &instance);
        // A worker that is gone answers nothing. What it left is a refusal, unless it had
        // told that the submission was accepted.
        respond_rx.recv().unwrap_or_else(|_| {
            if accepted.load(Ordering::Acquire) {
                Completion::AcceptedFailure(lake_submit::unclassified(LakeOutcome::PHASE_EXECUTION))
            } else {
                Completion::Refused(lake_submit::unclassified(construction))
            }
        })
    }

    fn usage(&self) -> QueueUsage {
        self.ledger.usage()
    }
    fn execute(&self, translated: &TranslatedPlan) -> Result<FragmentResult, String> {
        let (respond_tx, respond_rx) = channel();
        let request = Request::Execute(ExecuteRequest {
            plan: translated.to_substrait_bytes(),
            respond: respond_tx,
        });
        self.send(request)?;
        let batches = respond_rx
            .recv()
            .map_err(|_| "sirius-engine thread dropped the response".to_string())??;
        Ok(FragmentResult::new(batches))
    }
}

/// The steps of a fragment on the engine, as the controller of an attempt drives them. A
/// fragment that is built stays with the controller between the steps; the engine runs one
/// call at a time, whichever thread makes it.
#[derive(Debug)]
pub struct EngineSteps {
    engine: Arc<SiriusEngine>,
}

/// A fragment that is built on the engine.
pub struct EngineBuilt {
    fragment: Mutex<sirius_ffi::Fragment>,
    /// Its share of the fragments that are built and have not run.
    unrun: Mutex<Option<Reservation>>,
}

impl EngineSteps {
    pub fn new(engine: Arc<SiriusEngine>) -> Self {
        Self { engine }
    }

    fn fragment(built: &EngineBuilt) -> std::sync::MutexGuard<'_, sirius_ffi::Fragment> {
        built
            .fragment
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl crate::query_controller::StepExecutor for EngineSteps {
    type Built = EngineBuilt;

    /// Declares the scans, the set of stores it is given and the streams of the plan on a
    /// fragment, and builds it. Nothing is checked again here: the set is the one the
    /// controller selected.
    fn build(&self, submission: Submission) -> Result<EngineBuilt, LakeOutcome> {
        use LakeOutcome as Phase;
        let plan = &submission.plan;
        let construction = Phase::PHASE_CONSTRUCTION;
        if !plan.lake_scans.is_empty() && !self.engine.lake_enabled {
            return Err(lake_submit::lake_disabled());
        }
        let (respond, made) = channel();
        let unclassified = |_| lake_submit::unclassified(construction);
        self.engine
            .send(Request::Fragment(respond))
            .map_err(unclassified)?;
        let mut fragment = made
            .recv()
            .map_err(|_| lake_submit::unclassified(construction))?
            .map_err(unclassified)?;
        for scan in &plan.lake_scans {
            fragment
                .declare_scan(scan.scan_id, &engine_scan(scan))
                .map_err(|err| outcome_of(&err, construction))?;
        }
        if let Some(stores) = &submission.stores {
            fragment
                .bind_object_stores(stores.engine_set())
                .map_err(|err| outcome_of(&err, construction))?;
        }
        // A root reads what its sender produced as a stream: the stream has no file to take a
        // schema from, so its columns are declared. One sender, the first, closes it.
        for input in &plan.stream_inputs {
            let stream = u64::try_from(input.node_id)
                .map_err(|_| lake_submit::unclassified(construction))?;
            for column in &input.columns {
                fragment
                    .declare_input_column(stream, &column.name, &column.ty)
                    .map_err(|_| lake_submit::unclassified(construction))?;
            }
        }
        if let Some(stream) = plan.output_stream {
            let stream =
                u64::try_from(stream).map_err(|_| lake_submit::unclassified(construction))?;
            fragment
                .declare_output(stream)
                .map_err(|_| lake_submit::unclassified(construction))?;
        }
        // A fragment that is built and has not run has its share before it is built.
        let Some(unrun) = self.engine.ledger.reserve_built() else {
            return Err(lake_submit::process_limit(Phase::PHASE_VALIDATION));
        };
        fragment
            .build_typed(&plan.to_substrait_bytes())
            .map_err(|err| outcome_of(&err, Phase::PHASE_VALIDATION))?;
        Ok(EngineBuilt {
            fragment: Mutex::new(fragment),
            unrun: Mutex::new(Some(unrun)),
        })
    }

    fn prepare(&self, built: &EngineBuilt) -> Result<(), LakeOutcome> {
        Self::fragment(built)
            .prepare()
            .map_err(|err| outcome_of(&err, LakeOutcome::PHASE_PREPARATION))
    }

    fn run(&self, built: &EngineBuilt) -> Result<(), LakeOutcome> {
        let ran = Self::fragment(built).run_typed();
        // It ran, or it is finished: either way it is no longer built and unrun.
        built
            .unrun
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        ran.map_err(|err| outcome_of(&err, LakeOutcome::PHASE_EXECUTION))
    }

    fn relay(
        &self,
        from: &EngineBuilt,
        source_stream_id: u64,
        to: &EngineBuilt,
        input_stream_id: u64,
        sender_id: u32,
    ) -> Result<usize, LakeOutcome> {
        let mut source = Self::fragment(from);
        Self::fragment(to)
            .relay_from_typed(&mut source, source_stream_id, input_stream_id, sender_id)
            .map_err(|err| outcome_of(&err, LakeOutcome::PHASE_EXECUTION))
    }

    fn take_result(&self, built: &EngineBuilt) -> Result<FragmentResult, LakeOutcome> {
        let execution = LakeOutcome::PHASE_EXECUTION;
        let result = Self::fragment(built)
            .result_to_arrow_typed()
            .map_err(|err| outcome_of(&err, execution))?;
        // The result waits to be delivered: it has its share until it is dropped.
        let bytes = result
            .batches
            .iter()
            .map(RecordBatch::get_array_memory_size)
            .sum();
        let Some(parked) = self.engine.ledger.reserve_parked(bytes) else {
            return Err(lake_submit::process_limit(execution));
        };
        let mut done = FragmentResult::new(result.batches);
        done.parked = Some(Arc::new(parked));
        Ok(done)
    }

    fn release(&self, built: EngineBuilt) {
        drop(built);
    }
}

impl Drop for SiriusEngine {
    fn drop(&mut self) {
        // Close the request channel so the engine thread's `recv()` returns and it drops the
        // context, then join for an ordered, complete teardown. The sender must drop before the
        // join or `recv()` would block forever.
        self.requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(thread) = self
            .thread
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Array, ArrayRef, Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;

    use super::*;

    /// Builds a single-file `local_files` parquet read plan with `names` as the root output
    /// names — the shape DuckDB's Substrait reader resolves to `parquet_scan(<path>)`.
    fn local_files_plan(path: &str, names: Vec<String>) -> TranslatedPlan {
        use substrait::proto::read_rel::local_files::FileOrFiles;
        use substrait::proto::read_rel::local_files::file_or_files::{
            FileFormat, ParquetReadOptions, PathType,
        };
        use substrait::proto::read_rel::{LocalFiles, ReadType};
        use substrait::proto::{Plan, PlanRel, ReadRel, Rel, RelRoot, plan_rel, rel};

        let read = Rel {
            rel_type: Some(rel::RelType::Read(Box::new(ReadRel {
                read_type: Some(ReadType::LocalFiles(LocalFiles {
                    items: vec![FileOrFiles {
                        path_type: Some(PathType::UriFile(path.to_string())),
                        file_format: Some(FileFormat::Parquet(ParquetReadOptions {})),
                        ..Default::default()
                    }],
                    ..Default::default()
                })),
                ..Default::default()
            }))),
        };
        let plan = Plan {
            relations: vec![PlanRel {
                rel_type: Some(plan_rel::RelType::Root(RelRoot {
                    input: Some(read),
                    names: names.clone(),
                })),
            }],
            ..Default::default()
        };
        TranslatedPlan {
            plan,
            output_names: names,
            output_partition_columns: None,
            stream_inputs: Vec::new(),
            lake_scans: Vec::new(),
            store_properties: Vec::new(),
            raw_ranges: Vec::new(),
            output_stream: None,
        }
    }

    /// Like [`local_files_plan`] but declares a `base_schema` (names + types) on the read — the
    /// shape the translator emits for a `FILES()` scan. DuckDB's Substrait reader projects the
    /// parquet columns onto these names, so a pruned/reordered `base_schema` selects columns by
    /// name rather than by file position. `columns` is `(name, is_string)` in output order.
    fn local_files_plan_with_base_schema(path: &str, columns: &[(&str, bool)]) -> TranslatedPlan {
        use substrait::proto::read_rel::local_files::FileOrFiles;
        use substrait::proto::read_rel::local_files::file_or_files::{
            FileFormat, ParquetReadOptions, PathType,
        };
        use substrait::proto::read_rel::{LocalFiles, ReadType};
        use substrait::proto::{
            NamedStruct, Plan, PlanRel, ReadRel, Rel, RelRoot, Type, plan_rel, rel, r#type,
        };

        let names: Vec<String> = columns.iter().map(|(name, _)| name.to_string()).collect();
        let types: Vec<Type> = columns
            .iter()
            .map(|(_, is_string)| {
                let kind = if *is_string {
                    r#type::Kind::String(r#type::String {
                        type_variation_reference: 0,
                        nullability: r#type::Nullability::Nullable as i32,
                    })
                } else {
                    r#type::Kind::I64(r#type::I64 {
                        type_variation_reference: 0,
                        nullability: r#type::Nullability::Nullable as i32,
                    })
                };
                Type { kind: Some(kind) }
            })
            .collect();
        let read = Rel {
            rel_type: Some(rel::RelType::Read(Box::new(ReadRel {
                base_schema: Some(NamedStruct {
                    names: names.clone(),
                    r#struct: Some(r#type::Struct {
                        types,
                        type_variation_reference: 0,
                        nullability: r#type::Nullability::Required as i32,
                    }),
                }),
                read_type: Some(ReadType::LocalFiles(LocalFiles {
                    items: vec![FileOrFiles {
                        path_type: Some(PathType::UriFile(path.to_string())),
                        file_format: Some(FileFormat::Parquet(ParquetReadOptions {})),
                        ..Default::default()
                    }],
                    ..Default::default()
                })),
                ..Default::default()
            }))),
        };
        let plan = Plan {
            relations: vec![PlanRel {
                rel_type: Some(plan_rel::RelType::Root(RelRoot {
                    input: Some(read),
                    names: names.clone(),
                })),
            }],
            ..Default::default()
        };
        TranslatedPlan {
            plan,
            output_names: names,
            output_partition_columns: None,
            stream_inputs: Vec::new(),
            lake_scans: Vec::new(),
            store_properties: Vec::new(),
            raw_ranges: Vec::new(),
            output_stream: None,
        }
    }

    /// Replays a Substrait plan dumped via `SIRIUS_CN_DUMP_FRAGMENTS` (path in
    /// `SIRIUS_SUBSTRAIT_PLAN`) against the engine — a debug harness for diagnosing a captured
    /// plan in isolation, outside the FE/CN loop.
    #[test]
    #[ignore = "debug harness: set SIRIUS_SUBSTRAIT_PLAN to a dumped plan and run with a GPU"]
    fn engine_replays_dumped_substrait_plan() {
        let path = std::env::var("SIRIUS_SUBSTRAIT_PLAN").expect("SIRIUS_SUBSTRAIT_PLAN not set");
        let plan = std::fs::read(&path).expect("read dumped substrait plan");
        let engine = SiriusEngine::start(None).expect("bring up sirius engine");
        let (respond_tx, respond_rx) = channel();
        engine
            .requests
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .send(Request::Execute(ExecuteRequest {
                plan,
                respond: respond_tx,
            }))
            .unwrap();
        let batches = respond_rx
            .recv()
            .expect("engine response")
            .expect("execute");
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        eprintln!("plan {path} returned {rows} row(s)");
        for batch in &batches {
            eprintln!("{batch:?}");
        }
    }

    /// End-to-end: drive a `local_files` parquet plan through the engine actor and read the rows
    /// back. Exercises the dedicated-thread bring-up, the channel round-trip, and GPU execution.
    /// Requires a GPU and `LD_LIBRARY_PATH` to the built engine, like the `sirius-ffi` crate's context
    /// test.
    #[test]
    fn engine_executes_local_files_plan() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rows.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let ids: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3]));
        let names: ArrayRef = Arc::new(StringArray::from(vec!["a", "b", "c"]));
        let batch = RecordBatch::try_new(schema.clone(), vec![ids, names]).unwrap();
        {
            let file = std::fs::File::create(&path).unwrap();
            let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }

        let plan = local_files_plan(
            path.to_str().unwrap(),
            vec!["id".to_string(), "name".to_string()],
        );

        let engine = SiriusEngine::start(None).expect("bring up sirius engine");
        let result = engine.execute(&plan).expect("execute fragment on GPU");
        let total_rows: usize = result.batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 3, "expected 3 rows from the parquet fixture");

        // A `base_schema` that prunes and reorders the file's columns must bind by name, not by
        // file position (exercises the Substrait reader's `local_files` projection). The fixture
        // file is [id, name, extra]; the plan asks for [name, id], so a positional bind would
        // return the wrong columns.
        let cols_path = dir.path().join("cols.parquet");
        let cols_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
            Field::new("extra", DataType::Int64, false),
        ]));
        let cols_batch = RecordBatch::try_new(
            cols_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
                Arc::new(StringArray::from(vec!["a", "b", "c"])) as ArrayRef,
                Arc::new(Int64Array::from(vec![10, 20, 30])) as ArrayRef,
            ],
        )
        .unwrap();
        {
            let file = std::fs::File::create(&cols_path).unwrap();
            let mut writer = ArrowWriter::try_new(file, cols_schema, None).unwrap();
            writer.write(&cols_batch).unwrap();
            writer.close().unwrap();
        }

        let pruned = local_files_plan_with_base_schema(
            cols_path.to_str().unwrap(),
            &[("name", true), ("id", false)],
        );
        let result = engine
            .execute(&pruned)
            .expect("execute pruned fragment on GPU");
        let batch = result
            .batches
            .iter()
            .find(|batch| batch.num_rows() > 0)
            .expect("a non-empty result batch");
        assert_eq!(batch.num_columns(), 2, "base_schema pruned to two columns");
        assert_eq!(batch.schema().field(0).name(), "name");
        assert_eq!(batch.schema().field(1).name(), "id");
        // Bound by name, not position: column 0 carries the strings, column 1 the ids.
        let name_col = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("first output column is the utf8 name column");
        assert_eq!(name_col.value(0), "a");
        let id_col = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("second output column is the int64 id column");
        assert_eq!(id_col.value(0), 1);
    }
}
