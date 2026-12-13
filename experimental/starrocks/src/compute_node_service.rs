use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[cfg(test)]
use crate::fragment_executor::StubExecutor;
use crate::fragment_executor::{FragmentExecutor, FragmentResult};
use crate::lake_host::LakeHost;
use crate::lake_submit::{
    self, AttemptId, Completion, EngineCapability, InstanceId, StoreSetHandle, Submission,
    SubmissionObserver,
};
use crate::proto::starrocks::{
    PExecBatchPlanFragmentsRequest, PExecBatchPlanFragmentsResult, PExecPlanFragmentRequest,
    PExecPlanFragmentResult, PFetchDataRequest, PFetchDataResult, PGetFileSchemaRequest,
    PGetFileSchemaResult, PSlotDescriptor, StatusPb, p_internal_service_brpc::PInternalService,
};
use crate::query_controller::{DispatchReply, GroupRoute};
use crate::redact::redact_debug;
use crate::result_encoder::{self, ThriftBinary};
use crate::result_store::{Ended, Fetched, FragmentInstanceId, Kept, RESULT_OVERHEAD, ResultStore};
#[cfg(feature = "testing")]
use crate::testing::GroupRootHandoff;
use starrocks_plan_translator::{
    AttemptKey, LakeClassKind, LakeOutcome, PlanTranslator, ReasonCode, TranslateError,
    TranslatedPlan,
};
use starrocks_thrift::{
    data_sinks::{TDataSinkType, TResultSinkType},
    descriptors::TDescriptorTable,
    internal_service::{
        TExecBatchPlanFragmentsParams, TExecPlanFragmentParams, TGetFileSchemaRequest,
    },
    plan_nodes::TFileFormatType,
    status_code::TStatusCode,
};
use thrift::{
    protocol::{TBinaryInputProtocol, TSerializable},
    transport::TBufferChannel,
};
use tracing::{info, instrument};

/// Sirius compute-node implementation of StarRocks PInternalService.
///
/// Plan-fragment translation is the first implemented RPC path; future
/// compute-node tasks should land here behind the generated service facade.
#[derive(Clone, Debug)]
pub(crate) struct SiriusComputeNodeService {
    /// Reusable StarRocks thrift-to-Substrait fragment translator.
    translator: PlanTranslator,
    /// Executes a translated fragment into Arrow result batches. Production injects the GPU-backed
    /// `SiriusEngine` (via [`with_executor`](Self::with_executor)); tests use a stub.
    executor: Arc<dyn FragmentExecutor>,
    /// Buffers executed-fragment results for FE `fetch_data` collection. Shared across BRPC
    /// connections so a `fetch_data` poll sees what an `exec_plan_fragment` buffered.
    results: Arc<ResultStore>,
    /// Descriptor tables retained for StarRocks's per-query cache protocol.
    descriptor_tables: Arc<Mutex<HashMap<FragmentInstanceId, TDescriptorTable>>>,
    /// What the linked library says of its interface for declared scans.
    capability: Capability,
    /// This compute node's switch for declared scans. Off unless it is started with them on.
    lake_enabled: Arc<AtomicBool>,
    /// What the service handed on, in counts.
    #[cfg(feature = "testing")]
    counters: Arc<Counters>,
    /// What the host designates for scans of lake tables: where they may read, the epoch of
    /// this node's tickets and the receipts of the attempts.
    lake_host: Arc<LakeHost>,
    /// A translation that stands in for the translator's.
    #[cfg(feature = "testing")]
    translate_with: Option<TranslateWith>,
    /// Instances whose next result fails in the encoder.
    #[cfg(feature = "testing")]
    encoder_faults: Arc<Mutex<std::collections::HashSet<FragmentInstanceId>>>,
    #[cfg(feature = "testing")]
    group_root_handoff: Option<Arc<dyn GroupRootHandoff>>,
    /// The controller of the attempts that have two instances on this node, when this node
    /// serves them.
    group: Option<Arc<dyn GroupRoute>>,
}

/// The library's capability, as the service keeps it.
#[derive(Clone)]
struct Capability(Arc<dyn EngineCapability>);

impl std::fmt::Debug for Capability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Capability")
            .field(&self.0.lake_abi())
            .finish()
    }
}

/// A translation that stands in for the translator's, for tests.
#[cfg(feature = "testing")]
pub(crate) type TranslateFn = dyn Fn(&TExecPlanFragmentParams) -> std::result::Result<TranslatedPlan, TranslateError>
    + Send
    + Sync;

#[cfg(feature = "testing")]
#[derive(Clone)]
struct TranslateWith(Arc<TranslateFn>);

#[cfg(feature = "testing")]
impl std::fmt::Debug for TranslateWith {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TranslateWith")
    }
}

/// What the service handed on.
#[cfg(feature = "testing")]
#[derive(Debug, Default)]
struct Counters {
    declarations_emitted: std::sync::atomic::AtomicUsize,
    enqueued: std::sync::atomic::AtomicUsize,
    submits: std::sync::atomic::AtomicUsize,
    executes: std::sync::atomic::AtomicUsize,
}

/// One dispatch of an instance, from the moment its request names the instance. It holds the
/// instance id unless a dispatch with declared scans that is worked on keeps it. A dispatch
/// that is dropped before it ended — it returned an error, or unwound — gives the id up: a
/// fetch that waits is woken, and a later dispatch is not refused as a duplicate.
struct Dispatch<'a> {
    results: &'a ResultStore,
    id: FragmentInstanceId,
    /// The generation the dispatch holds the id with; `None` when it does not hold it.
    generation: Option<u64>,
    ended: bool,
}

impl<'a> Dispatch<'a> {
    fn start(results: &'a ResultStore, id: FragmentInstanceId) -> Self {
        Self {
            results,
            id,
            generation: results.begin(id).ok(),
            ended: false,
        }
    }

    /// Leaves the record to whoever ends the attempt the dispatch belongs to: it stays in
    /// flight, and a fetch waits for it.
    fn hand_over(&mut self) {
        self.ended = true;
    }

    fn end(&mut self, ended: Ended) -> Kept {
        self.ended = true;
        match self.generation {
            Some(generation) => self.results.end(self.id, generation, ended),
            None => Kept::Stale,
        }
    }

    /// Gives the dispatch up. For a dispatch with declared scans: the outcome its record now
    /// holds, and whether it had been accepted.
    fn abandon(&mut self) -> Option<(bool, LakeOutcome)> {
        self.ended = true;
        self.results.abandon(self.id, self.generation?)
    }
}

impl Drop for Dispatch<'_> {
    fn drop(&mut self) {
        if !self.ended {
            self.abandon();
        }
    }
}

/// The service's notice of what the executor does with one dispatch.
struct DispatchObserver {
    results: Arc<ResultStore>,
    id: FragmentInstanceId,
    generation: u64,
    #[cfg(feature = "testing")]
    counters: Arc<Counters>,
}

impl SubmissionObserver for DispatchObserver {
    fn admitted(&self, _: &AttemptId, _: &InstanceId) {
        #[cfg(feature = "testing")]
        self.counters.enqueued.fetch_add(1, Ordering::Relaxed);
    }

    fn accepted(&self, _: &AttemptId, _: &InstanceId, _: Option<&Arc<StoreSetHandle>>) {
        self.results.accept(self.id, self.generation);
    }
}

/// What a failed dispatch answers on the wire: a status code of the frontend's protocol and a
/// message.
#[derive(Debug)]
pub(crate) struct DispatchError {
    code: TStatusCode,
    message: String,
}

impl From<String> for DispatchError {
    fn from(message: String) -> Self {
        Self {
            code: TStatusCode::INTERNAL_ERROR,
            message,
        }
    }
}

impl DispatchError {
    /// The wire form of a lake outcome: a status code for its class, and a message of the
    /// class, the engine's reason number or the name of a reason this compute node defines,
    /// and the phase. Nothing of the engine's text, of a location, of a column or of a reason
    /// that is not listed goes to the frontend.
    fn lake(what: &str, outcome: &LakeOutcome) -> Self {
        let (code, class) = match outcome.class {
            LakeClassKind::Invalid => (TStatusCode::INVALID_ARGUMENT, "invalid".to_string()),
            LakeClassKind::Unsupported => (
                TStatusCode::NOT_IMPLEMENTED_ERROR,
                "unsupported".to_string(),
            ),
            LakeClassKind::Failed => (TStatusCode::INTERNAL_ERROR, "failed".to_string()),
            LakeClassKind::Cancelled => (TStatusCode::CANCELLED, "cancelled".to_string()),
            LakeClassKind::Unknown(byte) => (TStatusCode::INTERNAL_ERROR, format!("class {byte}")),
        };
        let reason = match outcome.reason {
            ReasonCode::Engine(number) => format!("engine reason {number}"),
            ReasonCode::Cn(reason) => reason.wire_token().to_string(),
        };
        Self {
            code,
            message: format!(
                "declared scan {what}: {class}, {reason}, phase {}",
                outcome.phase
            ),
        }
    }

    fn prefixed(mut self, prefix: &str) -> Self {
        self.message = format!("{prefix}: {}", self.message);
        self
    }

    fn into_status(self) -> StatusPb {
        StatusPb {
            status_code: self.code.0,
            error_msgs: vec![self.message],
        }
    }
}

impl SiriusComputeNodeService {
    /// Test-only constructor with the placeholder [`StubExecutor`]. Production injects a real
    /// executor via [`with_executor`](Self::with_executor).
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::with_executor(Arc::new(StubExecutor))
    }

    /// Builds the service with a caller-provided fragment executor (e.g. the GPU-backed
    /// `SiriusEngine`), shared across BRPC connections via the `Arc`.
    pub(crate) fn with_executor(executor: Arc<dyn FragmentExecutor>) -> Self {
        Self::with_engine(
            executor,
            Arc::new(lake_submit::NoLakeCapability),
            false,
            LakeHost::default(),
        )
    }

    /// Builds the service for an engine: `capability` says what the linked library speaks of
    /// declared scans, `lake_enabled` is this compute node's switch for them, and `lake_host`
    /// is what the host designates for scans of lake tables.
    pub(crate) fn with_engine(
        executor: Arc<dyn FragmentExecutor>,
        capability: Arc<dyn EngineCapability>,
        lake_enabled: bool,
        lake_host: LakeHost,
    ) -> Self {
        Self {
            translator: PlanTranslator::new(),
            executor,
            results: Arc::new(ResultStore::default()),
            descriptor_tables: Arc::new(Mutex::new(HashMap::new())),
            capability: Capability(capability),
            lake_enabled: Arc::new(AtomicBool::new(lake_enabled)),
            #[cfg(feature = "testing")]
            counters: Arc::default(),
            lake_host: Arc::new(lake_host),
            #[cfg(feature = "testing")]
            translate_with: None,
            #[cfg(feature = "testing")]
            encoder_faults: Arc::default(),
            #[cfg(feature = "testing")]
            group_root_handoff: None,
            group: None,
        }
    }

    /// Serves the attempts that have two instances on this node through `group`.
    pub(crate) fn with_group(mut self, group: Arc<dyn GroupRoute>) -> Self {
        self.group = Some(group);
        self
    }
}

impl PInternalService for SiriusComputeNodeService {
    /// A group root can return OK once its build is committed and it is parked for its
    /// sender. Its rows or a later failure go to `fetch_data`.
    #[instrument(skip_all)]
    async fn exec_plan_fragment(
        &self,
        request: PExecPlanFragmentRequest,
        attachment: Vec<u8>,
    ) -> Result<crate::prpc::Reply<PExecPlanFragmentResult>, crate::prpc::Error> {
        // Translate + execute on a blocking worker, not the BRPC current-thread runtime: a real GPU
        // executor blocks for the whole query, so running it inline would stall fetch_data,
        // connection cleanup, and shutdown cancellation until it returns.
        let protocol = request.attachment_protocol;
        let service = self.clone();
        let outcome = tokio::task::spawn_blocking(move || {
            service.exec_single_attachment(protocol.as_deref(), &attachment)
        })
        .await;
        let status = match outcome {
            Ok(result) => Self::dispatch_status(result),
            Err(_) => Self::internal_error("fragment execution task failed"),
        };
        Ok(Self::exec_plan_result(status).into())
    }

    /// Dispatches a batch in order, stopping at the first error. A parked root does not
    /// prevent a later instance in the batch from running.
    #[instrument(skip_all)]
    async fn exec_batch_plan_fragments(
        &self,
        request: PExecBatchPlanFragmentsRequest,
        attachment: Vec<u8>,
    ) -> Result<crate::prpc::Reply<PExecBatchPlanFragmentsResult>, crate::prpc::Error> {
        // Like `exec_plan_fragment`, an instance can run a RESULT_SINK fragment on the GPU, so
        // offload to a blocking worker rather than blocking the BRPC current-thread runtime.
        let protocol = request.attachment_protocol;
        let service = self.clone();
        let outcome = tokio::task::spawn_blocking(move || {
            service.translate_batch_attachment(protocol.as_deref(), &attachment)
        })
        .await;
        let status = match outcome {
            Ok(result) => Self::dispatch_status(result),
            Err(_) => Self::internal_error("batch fragment execution task failed"),
        };
        Ok(PExecBatchPlanFragmentsResult {
            status: Some(status),
        }
        .into())
    }

    /// Returns buffered fragment results to the FE, which polls this until end-of-stream. The
    /// serialized `TResultBatch` rows ride in the BRPC response attachment.
    #[instrument(skip_all)]
    async fn fetch_data(
        &self,
        request: PFetchDataRequest,
        _attachment: Vec<u8>,
    ) -> Result<crate::prpc::Reply<PFetchDataResult>, crate::prpc::Error> {
        let id = FragmentInstanceId::from(&request.finst_id);
        // A fetch of an instance whose dispatch with declared scans is still worked on, or whose
        // rows are being written to another fetch, waits for that dispatch on a blocking
        // worker: the runtime stays free.
        let (result, attachment, delivery) = match self.results.try_fetch(id) {
            Fetched::Waiting(generation) => {
                let service = self.clone();
                let waited = tokio::task::spawn_blocking(move || {
                    let fetched = service.results.fetch_after(id, generation);
                    service.fetch_reply(id, fetched)
                });
                match waited.await {
                    Ok(reply) => reply,
                    Err(_) => (
                        Self::fetch_data_result(Self::internal_error("fetch task failed"), 0, true),
                        Vec::new(),
                        None,
                    ),
                }
            }
            fetched => self.fetch_reply(id, fetched),
        };
        Ok(crate::prpc::Reply::with_attachment(result, attachment).tracked(delivery))
    }

    /// Infers the schema of the FILES() target so the FE can resolve the table function.
    #[instrument(skip_all)]
    async fn get_file_schema(
        &self,
        _request: PGetFileSchemaRequest,
        attachment: Vec<u8>,
    ) -> Result<crate::prpc::Reply<PGetFileSchemaResult>, crate::prpc::Error> {
        let result = match Self::file_schema_from_attachment(&attachment).await {
            Ok(schema) => PGetFileSchemaResult {
                status: Self::ok_status(),
                schema,
            },
            Err(err) => PGetFileSchemaResult {
                status: Self::internal_error(err),
                schema: Vec::new(),
            },
        };
        Ok(result.into())
    }
}

impl SiriusComputeNodeService {
    /// Deserializes one binary-thrift TExecPlanFragmentParams attachment and processes it.
    fn exec_single_attachment(
        &self,
        protocol: Option<&str>,
        attachment: &[u8],
    ) -> std::result::Result<(), DispatchError> {
        Self::ensure_binary_protocol(protocol)?;
        let params = Self::deserialize_binary::<TExecPlanFragmentParams>(attachment)
            .map_err(|err| format!("failed to deserialize TExecPlanFragmentParams: {err}"))?;
        self.process_fragment(&params)
    }

    /// Dispatches a single fragment with the same result handling as a batch member.
    pub(crate) fn process_fragment(
        &self,
        params: &TExecPlanFragmentParams,
    ) -> std::result::Result<(), DispatchError> {
        let dispatch = self.start_dispatch(params);
        self.process_started(params, dispatch)
    }

    /// Takes the instance id of a request that names an instance. A dispatch takes its id
    /// before anything in it can fail or take long: from then on nothing an earlier dispatch
    /// left under the id is fetched, however this one ends, and dispatches of one id are
    /// ordered as they come by here.
    fn start_dispatch(&self, params: &TExecPlanFragmentParams) -> Option<Dispatch<'_>> {
        Self::fragment_instance_id(params).map(|id| Dispatch::start(&self.results, id))
    }

    /// Works on a dispatch that holds its instance id, when its request names one.
    fn process_started(
        &self,
        params: &TExecPlanFragmentParams,
        dispatch: Option<Dispatch<'_>>,
    ) -> std::result::Result<(), DispatchError> {
        let params = self.resolve_descriptor_table(params)?;
        let dump_seq = Self::dump_fragment(&params);
        // Survey mode: accept every fragment so the FE dispatches (and we dump) the whole
        // plan even when translation fails. Queries still fail at fetch_data.
        if std::env::var_os("SIRIUS_CN_TRANSLATE_ONLY").is_some() {
            if let Err(err) = self.translate_fragment_logged(&params, dump_seq) {
                tracing::warn!(error = %err, "translate-only mode: accepting untranslatable fragment");
            }
            return Ok(());
        }
        // An instance of an attempt with two instances on this node goes to the controller.
        match catch_unwind(AssertUnwindSafe(|| self.group_ticket(&params))) {
            Ok(Some((group, attempt))) => {
                return self.dispatch_group(group.as_ref(), attempt, &params, dispatch);
            }
            Ok(None) => {}
            Err(_) => {
                let cause = lake_submit::unclassified(LakeOutcome::PHASE_CONSTRUCTION);
                return Err(self.refuse_group(&params, dispatch, cause));
            }
        }
        let translated = match self.translate_fragment_logged(&params, dump_seq) {
            Ok(translated) => translated,
            Err(TranslateError::Lake { outcome, .. }) => {
                return Err(self.refuse_translation(dispatch, outcome));
            }
            Err(err) => return Err(err.to_string().into()),
        };
        self.execute_and_buffer(&params, translated, dispatch)
    }

    /// The controller and the ticket of a dispatch that belongs to an attempt with two
    /// instances on this node. An exhausted group query stays on this route for refusal.
    fn group_ticket(
        &self,
        params: &TExecPlanFragmentParams,
    ) -> Option<(Arc<dyn GroupRoute>, AttemptId)> {
        let group = self.group.as_ref()?;
        let exec = params.params.as_ref()?;
        let query = (exec.query_id.hi, exec.query_id.lo);
        if !group.routes_query(query) {
            let first = self.ticket(params)?;
            let receipts = self.lake_host.receipts.as_ref()?;
            if receipts.receipt_for(&first, params)?.members.len() != 2 {
                return None;
            }
        }
        Some((Arc::clone(group), group.ticket(query)))
    }

    fn refuse_group(
        &self,
        params: &TExecPlanFragmentParams,
        dispatch: Option<Dispatch<'_>>,
        cause: LakeOutcome,
    ) -> DispatchError {
        if matches!(Self::is_mysql_result_sink(params), Ok(false)) {
            DispatchError::lake("refused", &cause)
        } else {
            self.refuse_translation(dispatch, cause)
        }
    }

    /// Dispatches one instance of an attempt with two instances to the controller. The gate
    /// is checked before anything is declared. The record of the root stays in flight until
    /// the attempt has a result or a cause, so a fetch waits for it; a sender has no rows of
    /// its own and gives its id up.
    fn dispatch_group(
        &self,
        group: &dyn GroupRoute,
        attempt: AttemptId,
        params: &TExecPlanFragmentParams,
        dispatch: Option<Dispatch<'_>>,
    ) -> std::result::Result<(), DispatchError> {
        let enabled = self.lake_enabled.load(Ordering::Relaxed);
        let gate = catch_unwind(AssertUnwindSafe(|| {
            lake_submit::gate(self.capability.0.as_ref(), enabled)
        }))
        .unwrap_or_else(|_| Err(lake_submit::unclassified(LakeOutcome::PHASE_CONSTRUCTION)));
        if let Err(outcome) = gate {
            return Err(self.refuse_group(params, dispatch, outcome));
        }
        let is_root = Self::is_mysql_result_sink(params)?;
        let mut dispatch =
            dispatch.ok_or_else(|| "fragment is missing a fragment_instance_id".to_string())?;
        #[cfg(feature = "testing")]
        let instance = {
            let exec = params
                .params
                .as_ref()
                .ok_or_else(|| "fragment is missing its exec params".to_string())?;
            InstanceId {
                hi: exec.fragment_instance_id.hi,
                lo: exec.fragment_instance_id.lo,
            }
        };
        let root = if is_root {
            let duplicate = || DispatchError::lake("refused", &lake_submit::duplicate_instance());
            let generation = dispatch.generation.ok_or_else(duplicate)?;
            Some(
                self.results
                    .declare_root(dispatch.id, generation)
                    .ok_or_else(duplicate)?,
            )
        } else {
            None
        };
        let pending = root.as_ref().map(|root| root.generation);
        let reply = group.dispatch(attempt, params, root.as_ref());
        info!(
            epoch = attempt.epoch,
            root = is_root,
            controller_reply = ?reply,
            "dispatched a fragment instance of an attempt with two instances"
        );
        let mut failure = match reply {
            DispatchReply::Refused(outcome) => {
                if is_root {
                    dispatch.end(Ended::Refused(outcome));
                }
                return Err(DispatchError::lake("refused", &outcome));
            }
            DispatchReply::AcceptedFailure(outcome) => Some(outcome),
            DispatchReply::Accepted => None,
        };
        if failure.is_none()
            && let Some(root) = root
        {
            let handoff = catch_unwind(AssertUnwindSafe(|| {
                #[cfg(feature = "testing")]
                if let Some(hook) = &self.group_root_handoff {
                    hook.before_register(attempt, instance);
                }
                if !group.register_root(attempt, root) {
                    return false;
                }
                dispatch.hand_over();
                #[cfg(feature = "testing")]
                if let Some(hook) = &self.group_root_handoff {
                    hook.after_register(attempt, instance);
                }
                true
            }));
            if !matches!(handoff, Ok(true)) {
                failure = Some(lake_submit::unclassified(LakeOutcome::PHASE_EXECUTION));
            }
        }
        match group.finish_dispatch(attempt, pending, failure) {
            Err(outcome) => {
                if is_root && !dispatch.ended {
                    dispatch.end(Ended::Failed(outcome));
                }
                Err(DispatchError::lake("failed", &outcome))
            }
            Ok(None) => Ok(()),
            Ok(Some((root, rows))) => {
                let ended = catch_unwind(AssertUnwindSafe(|| self.encode_declared(root.id, &rows)))
                    .unwrap_or_else(|_| {
                        Ended::Failed(lake_submit::unclassified(LakeOutcome::PHASE_EXECUTION))
                    });
                Self::publish(ended, |ended| root.end(ended))
            }
        }
    }

    /// The translation refused the fragment's scans of lake tables. Nothing is submitted. The
    /// refusal is the outcome of the instance: its dispatch replies with it, and a fetch of
    /// the instance gets it.
    fn refuse_translation(
        &self,
        dispatch: Option<Dispatch<'_>>,
        outcome: LakeOutcome,
    ) -> DispatchError {
        if let Some(mut dispatch) = dispatch
            && let Some(generation) = dispatch.generation
            && self.results.declare(dispatch.id, generation)
        {
            dispatch.end(Ended::Refused(outcome));
        }
        DispatchError::lake("refused", &outcome)
    }

    /// The ticket of a dispatch: the query of the request and the epoch the host chose for
    /// this compute node. It is selected before the fragment is translated and independently
    /// of any receipt.
    fn ticket(&self, params: &TExecPlanFragmentParams) -> Option<AttemptId> {
        let exec = params.params.as_ref()?;
        Some(AttemptId {
            query_hi: exec.query_id.hi,
            query_lo: exec.query_id.lo,
            epoch: self.lake_host.epoch,
        })
    }

    /// Restores descriptor tables omitted by StarRocks's per-query cache protocol.
    fn resolve_descriptor_table(
        &self,
        params: &TExecPlanFragmentParams,
    ) -> std::result::Result<TExecPlanFragmentParams, String> {
        let mut resolved = params.clone();
        let Some(query_id) = params
            .params
            .as_ref()
            .map(|exec| FragmentInstanceId::from(&exec.query_id))
        else {
            return Ok(resolved);
        };
        let Some(desc) = params.desc_tbl.as_ref() else {
            return Ok(resolved);
        };
        let is_cached_reference = desc.is_cached == Some(true)
            && desc.slot_descriptors.as_ref().is_none_or(Vec::is_empty)
            && desc.tuple_descriptors.is_empty()
            && desc.table_descriptors.as_ref().is_none_or(Vec::is_empty);
        let mut cache = self
            .descriptor_tables
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if is_cached_reference {
            resolved.desc_tbl = Some(
                cache
                    .get(&query_id)
                    .cloned()
                    .ok_or_else(|| format!("descriptor table cache miss for query {query_id}"))?,
            );
        } else {
            cache.insert(query_id, desc.clone());
        }
        Ok(resolved)
    }

    /// Writes the received fragment params to `$SIRIUS_CN_DUMP_FRAGMENTS/fragment-<seq>.txt`
    /// for offline plan analysis: their debug form with every text replaced that is not a
    /// name of the plan, so no location, credential, entity tag, default value or literal is
    /// written ([`redact_debug`]). No-op when the variable is unset.
    fn dump_fragment(params: &TExecPlanFragmentParams) -> Option<u64> {
        use std::sync::atomic::{AtomicU64, Ordering};
        let Ok(dir) = std::env::var("SIRIUS_CN_DUMP_FRAGMENTS") else {
            return None;
        };
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::path::Path::new(&dir).join(format!("fragment-{seq:04}.txt"));
        if let Err(err) = std::fs::write(&path, redact_debug(&format!("{params:#?}"))) {
            tracing::warn!(error = %err, path = %path.display(), "failed to dump fragment params");
        }
        Some(seq)
    }

    /// Executes a RESULT_SINK fragment and buffers its rows. Non-result-sink fragments (e.g. a
    /// DATA_STREAM_SINK feeding another fragment) are translate-only. An unsupported result-sink
    /// format or a missing fragment instance id fails loudly so integration gaps surface as an
    /// error rather than as a silent empty result at `fetch_data`.
    fn execute_and_buffer(
        &self,
        params: &TExecPlanFragmentParams,
        translated: TranslatedPlan,
        dispatch: Option<Dispatch<'_>>,
    ) -> std::result::Result<(), DispatchError> {
        // A plan with declared scans is submitted or refused, whatever its sink: it is never
        // acknowledged without either, and never executed as plan bytes.
        if !translated.lake_scans.is_empty() {
            return self.submit_and_buffer(params, translated, dispatch);
        }
        if !Self::is_mysql_result_sink(params)? {
            return Ok(());
        }
        let mut dispatch = dispatch
            .ok_or_else(|| "RESULT_SINK fragment is missing a fragment_instance_id".to_string())?;
        if dispatch.generation.is_none() {
            let id = dispatch.id;
            return Err(
                format!("fragment instance {id} is being dispatched with declared scans").into(),
            );
        }
        #[cfg(feature = "testing")]
        self.counters.executes.fetch_add(1, Ordering::Relaxed);
        let result = self.executor.execute(&translated)?;
        let batch = result_encoder::MysqlResultEncoder::encode(&result.batches, 0)?;
        dispatch.end(Ended::Buffered(batch));
        Ok(())
    }

    /// Hands a plan with declared scans to the worker and keeps its rows for the fetch. The
    /// frontend gets a status code and a message without the engine's text.
    fn submit_and_buffer(
        &self,
        params: &TExecPlanFragmentParams,
        translated: TranslatedPlan,
        dispatch: Option<Dispatch<'_>>,
    ) -> std::result::Result<(), DispatchError> {
        let mut dispatch =
            dispatch.ok_or_else(|| "fragment is missing a fragment_instance_id".to_string())?;
        let id = dispatch.id;
        // A dispatch with declared scans that is worked on keeps the id and its record; so does
        // a newer dispatch that took the id while this one was translated.
        let duplicate = || DispatchError::lake("refused", &lake_submit::duplicate_instance());
        let generation = dispatch.generation.ok_or_else(duplicate)?;
        if !self.results.declare(id, generation) {
            return Err(duplicate());
        }
        // From here on the dispatch keeps the id, and a fetch waits for it. If it unwinds it is
        // given up, and its reply is the outcome its record holds: what unwound is not read.
        let run = AssertUnwindSafe(|| self.run_declared(params, id, generation, translated));
        let Ok(ended) = catch_unwind(run) else {
            let (accepted, outcome) = dispatch.abandon().unwrap_or((
                true,
                lake_submit::unclassified(LakeOutcome::PHASE_EXECUTION),
            ));
            let what = if accepted { "failed" } else { "refused" };
            return Err(DispatchError::lake(what, &outcome));
        };
        Self::publish(ended, |ended| dispatch.end(ended))
    }

    fn publish(
        ended: Ended,
        keep: impl FnOnce(Ended) -> Kept,
    ) -> std::result::Result<(), DispatchError> {
        let reply = match &ended {
            Ended::Buffered(_) | Ended::Rows { .. } => Ok(()),
            Ended::Refused(outcome) => Err(DispatchError::lake("refused", outcome)),
            Ended::Failed(outcome) => Err(DispatchError::lake("failed", outcome)),
        };
        match keep(ended) {
            Kept::Yes => reply,
            Kept::OverBound(outcome) => Err(DispatchError::lake("failed", &outcome)),
            // The record is of another dispatch by now: nothing of this one can be fetched.
            Kept::Stale => Err(DispatchError::lake(
                "failed",
                &lake_submit::unclassified(LakeOutcome::PHASE_EXECUTION),
            )),
        }
    }

    /// Gates, submits and encodes one dispatch of a plan with declared scans. The capability,
    /// the switch and the engine's own setting are checked before anything is declared or
    /// enqueued.
    fn run_declared(
        &self,
        params: &TExecPlanFragmentParams,
        id: FragmentInstanceId,
        generation: u64,
        translated: TranslatedPlan,
    ) -> Ended {
        let enabled = self.lake_enabled.load(Ordering::Relaxed);
        if let Err(outcome) = lake_submit::gate(self.capability.0.as_ref(), enabled) {
            return Ended::Refused(outcome);
        }
        // Only the root of a result is served; another fragment with declared scans belongs to
        // a topology that is not.
        let Some(exec) = params.params.as_ref() else {
            return Ended::Refused(lake_submit::unsupported_topology());
        };
        if !matches!(Self::is_mysql_result_sink(params), Ok(true)) {
            return Ended::Refused(lake_submit::unsupported_topology());
        }
        // The one place the store factory runs: here, not on the worker.
        let stores = if translated.store_properties.is_empty() {
            None
        } else {
            match StoreSetHandle::check(&translated.store_properties) {
                Ok(set) => Some(set),
                // A set that is malformed is the plan's defect; a factory that failed for
                // another reason is not.
                Err(lake_submit::SetRefusal::Invalid(_)) => {
                    return Ended::Refused(lake_submit::invalid_store());
                }
                Err(lake_submit::SetRefusal::Failed(_)) => {
                    return Ended::Refused(lake_submit::unclassified(
                        LakeOutcome::PHASE_CONSTRUCTION,
                    ));
                }
            }
        };
        // The attempt of the submission is the ticket the fragment was translated with.
        let Some(attempt) = self.ticket(params) else {
            return Ended::Refused(lake_submit::unsupported_topology());
        };
        #[cfg(feature = "testing")]
        self.counters
            .declarations_emitted
            .fetch_add(translated.lake_scans.len(), Ordering::Relaxed);
        let observer = Arc::new(DispatchObserver {
            results: Arc::clone(&self.results),
            id,
            generation,
            #[cfg(feature = "testing")]
            counters: Arc::clone(&self.counters),
        });
        let completion = self.executor.submit_observed(
            Submission {
                attempt,
                instance: InstanceId {
                    hi: exec.fragment_instance_id.hi,
                    lo: exec.fragment_instance_id.lo,
                },
                plan: Arc::new(translated),
                stores,
            },
            observer,
        );
        #[cfg(feature = "testing")]
        self.counters.submits.fetch_add(1, Ordering::Relaxed);
        match completion {
            Completion::Done(result) => self.encode_declared(id, &result),
            Completion::Refused(outcome) => Ended::Refused(outcome),
            Completion::AcceptedFailure(outcome) => Ended::Failed(outcome),
        }
    }

    fn encode_declared(&self, id: FragmentInstanceId, result: &FragmentResult) -> Ended {
        let Ok(bytes) = self.encode(id, result) else {
            return Ended::Failed(lake_submit::result_encoding());
        };
        // The encoded rows take their share before the Arrow result gives its own back.
        match result.retain(RESULT_OVERHEAD.saturating_add(bytes.len())) {
            Ok(share) => Ended::Rows { bytes, share },
            Err(()) => Ended::Failed(lake_submit::process_limit(LakeOutcome::PHASE_EXECUTION)),
        }
    }

    /// Encodes a result of a submission as the attachment of its fetch reply.
    fn encode(
        &self,
        _id: FragmentInstanceId,
        result: &FragmentResult,
    ) -> std::result::Result<Vec<u8>, String> {
        #[cfg(feature = "testing")]
        if self
            .encoder_faults
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&_id)
        {
            return Err("the encoder was made to fail".to_string());
        }
        result_encoder::MysqlResultEncoder::encode(result.batches(), 0)?.to_binary()
    }

    /// The next packet of an instance's result, its attachment, which holds the rows, and what
    /// is told of the reply's delivery. It waits while a dispatch of the instance with declared
    /// scans is worked on, or while its rows are being written to another fetch.
    #[cfg(feature = "testing")]
    pub(crate) fn fetch_next(
        &self,
        id: FragmentInstanceId,
    ) -> (PFetchDataResult, Vec<u8>, Option<crate::prpc::Delivery>) {
        let fetched = self.results.fetch(id);
        self.fetch_reply(id, fetched)
    }

    fn fetch_reply(
        &self,
        id: FragmentInstanceId,
        fetched: Fetched,
    ) -> (PFetchDataResult, Vec<u8>, Option<crate::prpc::Delivery>) {
        let failed =
            |status: StatusPb| (Self::fetch_data_result(status, 0, true), Vec::new(), None);
        match fetched {
            // An unknown id is an error, not EOS: it means this CN never buffered a result for
            // the fragment the FE is polling (wrong id, or a dispatch/result-sink path that did
            // not run), and StarRocks treats a missing result buffer as a failure rather than
            // an empty result.
            Fetched::Unknown => failed(Self::internal_error(format!(
                "no buffered result for fragment instance {id}"
            ))),
            Fetched::Buffered(batch) => match batch.to_binary() {
                Ok(bytes) => (
                    Self::fetch_data_result(Self::ok_status(), 0, false),
                    bytes,
                    None,
                ),
                Err(err) => failed(Self::internal_error(err)),
            },
            Fetched::Rows(bytes, ticket) => (
                Self::fetch_data_result(Self::ok_status(), 0, false),
                bytes,
                Some(crate::prpc::Delivery::new(move |delivered| {
                    ticket.settle(delivered)
                })),
            ),
            Fetched::Drained => (
                Self::fetch_data_result(Self::ok_status(), 1, true),
                Vec::new(),
                None,
            ),
            // The fetch of a refused or failed instance fails with the outcome that was latched.
            Fetched::Failed { accepted, outcome } => failed(
                DispatchError::lake(if accepted { "failed" } else { "refused" }, &outcome)
                    .into_status(),
            ),
            // The dispatch this fetch waited for is not the instance's dispatch any more, and
            // the fetch is not answered from another one.
            Fetched::Waiting(_) | Fetched::Stale => failed(Self::internal_error(format!(
                "fragment instance {id} was dispatched again"
            ))),
        }
    }

    /// The status a dispatch replies with.
    pub(crate) fn dispatch_status(result: std::result::Result<(), DispatchError>) -> StatusPb {
        match result {
            Ok(()) => Self::ok_status(),
            Err(err) => err.into_status(),
        }
    }

    /// Deserializes a FE batch attachment and merges common params into each instance.
    fn translate_batch_attachment(
        &self,
        protocol: Option<&str>,
        attachment: &[u8],
    ) -> std::result::Result<(), DispatchError> {
        Self::ensure_binary_protocol(protocol)?;
        let batch = Self::deserialize_binary::<TExecBatchPlanFragmentsParams>(attachment)
            .map_err(|err| format!("failed to deserialize TExecBatchPlanFragmentsParams: {err}"))?;
        self.process_batch(&batch)
    }

    /// Merges the common params of a batch into each of its instances and processes them.
    pub(crate) fn process_batch(
        &self,
        batch: &TExecBatchPlanFragmentsParams,
    ) -> std::result::Result<(), DispatchError> {
        // Every instance the batch names takes its id before anything in the batch can fail,
        // its common parameters included, and before any of them is worked on.
        let dispatches: Vec<_> = batch
            .unique_param_per_instance
            .iter()
            .flatten()
            .map(|instance| self.start_dispatch(instance))
            .collect();
        let common = batch
            .common_param
            .as_ref()
            .ok_or_else(|| "TExecBatchPlanFragmentsParams.common_param is missing".to_string())?;
        let instances = batch.unique_param_per_instance.as_ref().ok_or_else(|| {
            "TExecBatchPlanFragmentsParams.unique_param_per_instance is missing".to_string()
        })?;

        if instances.is_empty() {
            return Err(
                "TExecBatchPlanFragmentsParams.unique_param_per_instance is empty"
                    .to_string()
                    .into(),
            );
        }

        for (idx, (instance, dispatch)) in instances.iter().zip(dispatches).enumerate() {
            let mut params = instance.clone();
            if params.desc_tbl.is_none() {
                params.desc_tbl = common.desc_tbl.clone();
            }
            if params.query_globals.is_none() {
                params.query_globals = common.query_globals.clone();
            }
            if params.query_options.is_none() {
                params.query_options = common.query_options.clone();
            }
            if params.resource_info.is_none() {
                params.resource_info = common.resource_info.clone();
            }

            self.process_started(&params, dispatch)
                .map_err(|err| err.prefixed(&format!("fragment {idx}")))?;
        }

        Ok(())
    }

    /// Converts a StarRocks thrift plan fragment to Substrait, logs its protobuf debug output, and
    /// returns the translated plan for execution.
    #[instrument(skip_all)]
    fn translate_fragment_logged(
        &self,
        params: &TExecPlanFragmentParams,
        dump_seq: Option<u64>,
    ) -> std::result::Result<TranslatedPlan, TranslateError> {
        let translated = self.translate(params)?;
        // The plan reads a declared scan by the name the engine reserves for it: neither the
        // plan nor this line holds a location.
        info!(
            output_names = ?translated.output_names,
            plan = ?translated.plan,
            "translated StarRocks plan fragment"
        );
        Self::dump_substrait(&translated, dump_seq);
        Ok(translated)
    }

    /// Translates a fragment. The scans of lake tables are declared with the receipt of the
    /// dispatch's ticket, when the host has one, or the fragment is refused.
    fn translate(
        &self,
        params: &TExecPlanFragmentParams,
    ) -> std::result::Result<TranslatedPlan, TranslateError> {
        #[cfg(feature = "testing")]
        if let Some(translate) = &self.translate_with {
            return (translate.0)(params);
        }
        let Some(ticket) = self.ticket(params) else {
            return self.translator.translate_fragment(params);
        };
        let receipt = self
            .lake_host
            .receipts
            .as_ref()
            .and_then(|source| source.receipt_for(&ticket, params));
        self.translator.translate_fragment_with_receipt(
            params,
            &self.lake_host.config,
            &AttemptKey {
                query_hi: ticket.query_hi,
                query_lo: ticket.query_lo,
                epoch: ticket.epoch,
            },
            receipt.as_deref(),
        )
    }

    /// Writes the translated Substrait plan bytes to `$SIRIUS_CN_DUMP_FRAGMENTS/plan-<seq>.substrait`
    /// so a failing plan can be replayed against the engine in isolation. No-op when unset.
    fn dump_substrait(translated: &TranslatedPlan, dump_seq: Option<u64>) {
        let Ok(dir) = std::env::var("SIRIUS_CN_DUMP_FRAGMENTS") else {
            return;
        };
        let Some(seq) = dump_seq else {
            return;
        };
        let path = std::path::Path::new(&dir).join(format!("plan-{seq:04}.substrait"));
        if let Err(err) = std::fs::write(&path, translated.to_substrait_bytes()) {
            tracing::warn!(error = %err, path = %path.display(), "failed to dump substrait plan");
        }
    }

    /// Classifies the fragment output sink: `Ok(true)` for a MySQL text-protocol RESULT_SINK this
    /// CN can encode, `Ok(false)` for a non-result sink (translate-only), and `Err` for a
    /// RESULT_SINK whose format is not supported yet (binary rows, HTTP/FILE/Arrow Flight, etc.).
    /// The encoder only emits MySQL text rows, so other result-sink formats must be rejected
    /// rather than returned in the wrong wire format.
    fn is_mysql_result_sink(params: &TExecPlanFragmentParams) -> std::result::Result<bool, String> {
        let Some(sink) = params
            .fragment
            .as_ref()
            .and_then(|fragment| fragment.output_sink.as_ref())
        else {
            return Ok(false);
        };
        if sink.type_ != TDataSinkType::RESULT_SINK {
            return Ok(false);
        }
        // A RESULT_SINK with no nested detail defaults to MySQL text rows.
        let Some(result_sink) = sink.result_sink.as_ref() else {
            return Ok(true);
        };
        if matches!(result_sink.is_binary_row, Some(true)) {
            return Err("binary-row result sinks are not supported yet".to_string());
        }
        match result_sink.type_ {
            None | Some(TResultSinkType::MYSQL_PROTOCAL) => Ok(true),
            Some(other) => Err(format!("result sink type {other:?} is not supported yet")),
        }
    }

    /// Extracts the fragment instance id the FE later passes to `fetch_data`.
    fn fragment_instance_id(params: &TExecPlanFragmentParams) -> Option<FragmentInstanceId> {
        params
            .params
            .as_ref()
            .map(|exec| FragmentInstanceId::from(&exec.fragment_instance_id))
    }

    /// Extracts every parquet path from the binary-thrift attachment and infers one schema they all share.
    async fn file_schema_from_attachment(
        attachment: &[u8],
    ) -> std::result::Result<Vec<PSlotDescriptor>, String> {
        let request = Self::deserialize_binary::<TGetFileSchemaRequest>(attachment)
            .map_err(|err| format!("failed to deserialize TGetFileSchemaRequest: {err}"))?;
        let broker = request.scan_range.broker_scan_range.ok_or_else(|| {
            "TGetFileSchemaRequest scan_range carries no broker_scan_range".to_string()
        })?;
        if broker.ranges.is_empty() {
            return Err("broker_scan_range carries no file ranges".to_string());
        }
        let paths = broker
            .ranges
            .into_iter()
            .map(|range| {
                if range.format_type != TFileFormatType::FORMAT_PARQUET {
                    return Err(format!(
                        "unsupported file format {:?} for '{}'; only parquet schema inference is implemented",
                        range.format_type, range.path
                    ));
                }
                Ok(range.path)
            })
            .collect::<std::result::Result<Vec<_>, String>>()?;
        crate::file_schema::parquet_files_schema(&paths).await
    }

    /// Deserializes a thrift struct using the StarRocks binary attachment protocol.
    fn deserialize_binary<T>(bytes: &[u8]) -> thrift::Result<T>
    where
        T: TSerializable,
    {
        let mut channel = TBufferChannel::with_capacity(bytes.len(), 0);
        let bytes_copied = channel.set_readable_bytes(bytes);
        if bytes_copied != bytes.len() {
            return Err(thrift::Error::Application(thrift::ApplicationError::new(
                thrift::ApplicationErrorKind::Unknown,
                "failed to stage complete thrift payload".to_string(),
            )));
        }
        let mut protocol = TBinaryInputProtocol::new(channel, true);
        T::read_from_in_protocol(&mut protocol)
    }

    /// Rejects thrift attachment protocols that are not implemented by the Rust CN yet.
    fn ensure_binary_protocol(protocol: Option<&str>) -> std::result::Result<(), String> {
        match protocol.unwrap_or("binary").to_ascii_lowercase().as_str() {
            "binary" => Ok(()),
            other => Err(format!(
                "attachment protocol '{other}' is not supported yet; expected binary"
            )),
        }
    }

    /// Builds the required single-fragment response wrapper around a StarRocks status.
    fn exec_plan_result(status: StatusPb) -> PExecPlanFragmentResult {
        PExecPlanFragmentResult {
            status,
            closed_scan_nodes: Vec::new(),
        }
    }

    /// Builds a `fetch_data` response carrying the FE's packet-sequence and end-of-stream markers.
    fn fetch_data_result(status: StatusPb, packet_seq: i64, eos: bool) -> PFetchDataResult {
        PFetchDataResult {
            status,
            packet_seq: Some(packet_seq),
            eos: Some(eos),
            query_statistics: None,
        }
    }

    fn ok_status() -> StatusPb {
        StatusPb {
            status_code: TStatusCode::OK.0,
            error_msgs: Vec::new(),
        }
    }

    /// StarRocks INTERNAL_ERROR status carrying a user-visible error message.
    fn internal_error(message: impl Into<String>) -> StatusPb {
        StatusPb {
            status_code: TStatusCode::INTERNAL_ERROR.0,
            error_msgs: vec![message.into()],
        }
    }
}

#[cfg(feature = "testing")]
impl SiriusComputeNodeService {
    /// The service with `translate` in the translator's place, and its switch off.
    pub(crate) fn for_tests(
        executor: Arc<dyn FragmentExecutor>,
        capability: Arc<dyn EngineCapability>,
        translate: Box<TranslateFn>,
    ) -> Self {
        let mut service = Self::with_engine(executor, capability, false, LakeHost::default());
        service.translate_with = Some(TranslateWith(Arc::from(translate)));
        service
    }

    pub(crate) fn disposition(&self, instance: &InstanceId) -> Option<Completion> {
        self.results
            .disposition(FragmentInstanceId::from_halves(instance.hi, instance.lo))
    }

    pub(crate) fn counters(&self) -> crate::testing::AdapterCounters {
        crate::testing::AdapterCounters {
            declarations_emitted: self.counters.declarations_emitted.load(Ordering::Relaxed),
            enqueued: self.counters.enqueued.load(Ordering::Relaxed),
            submits: self.counters.submits.load(Ordering::Relaxed),
            executes: self.counters.executes.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn set_lake_enabled(&self, enabled: bool) {
        self.lake_enabled.store(enabled, Ordering::Relaxed);
    }

    pub(crate) fn observe_group_root(&mut self, observer: Arc<dyn GroupRootHandoff>) {
        self.group_root_handoff = Some(observer);
    }

    pub(crate) fn fail_next_encoding(&self, id: FragmentInstanceId) {
        self.encoder_faults
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use prost::Message;
    use starrocks_thrift::{
        data::TResultBatch,
        data_sinks::{TDataSink, TResultSink},
        descriptors::{TDescriptorTable, TSlotDescriptor, TTableDescriptor, TTupleDescriptor},
        internal_service::{InternalServiceVersion, TPlanFragmentExecParams},
        partitions::{TDataPartition, TPartitionType},
        plan_nodes::{TFileScanNode, TPlan, TPlanNode, TPlanNodeType},
        planner::TPlanFragment,
        types::{
            TPrimitiveType, TScalarType, TTableType, TTypeDesc, TTypeNode, TTypeNodeType, TUniqueId,
        },
    };
    use thrift::{protocol::TBinaryOutputProtocol, transport::TIoChannel};
    use tower::{Service, ServiceExt};

    use super::*;
    use crate::{
        proto::starrocks::{
            PFetchDataRequest, PUniqueId,
            p_internal_service_brpc::{PInternalServiceRouter, SERVICE_NAME, methods},
        },
        prpc,
    };

    #[test]
    fn exec_plan_fragment_translates_supported_scan() {
        // A supported one-node file scan should translate successfully and return OK.
        let result = call_exec_plan_fragment(
            PExecPlanFragmentRequest {
                attachment_protocol: Some("binary".to_string()),
            },
            serialize_binary(&supported_fragment()),
        );

        assert_eq!(result.status.status_code, TStatusCode::OK.0);
    }

    #[test]
    fn exec_plan_fragment_returns_internal_error_for_bad_attachment() {
        // Malformed thrift attachments are method-level StarRocks failures, not PRPC failures.
        let result = call_exec_plan_fragment(
            PExecPlanFragmentRequest {
                attachment_protocol: Some("binary".to_string()),
            },
            b"not thrift".to_vec(),
        );

        assert_eq!(result.status.status_code, TStatusCode::INTERNAL_ERROR.0);
        assert!(
            result.status.error_msgs[0].contains("failed to deserialize"),
            "{:?}",
            result.status.error_msgs
        );
    }

    #[test]
    fn exec_plan_fragment_rejects_unsupported_attachment_protocol() {
        // The generated service accepts the protobuf request, but the CN currently only
        // implements binary thrift attachments.
        let result = call_exec_plan_fragment(
            PExecPlanFragmentRequest {
                attachment_protocol: Some("compact".to_string()),
            },
            serialize_binary(&supported_fragment()),
        );

        assert_eq!(result.status.status_code, TStatusCode::INTERNAL_ERROR.0);
        assert!(
            result.status.error_msgs[0].contains("not supported yet"),
            "{:?}",
            result.status.error_msgs
        );
    }

    #[test]
    fn exec_batch_plan_fragments_translates_tpch_single_node_scans() {
        // This mirrors FE batch dispatch: shared descriptor metadata in common_param,
        // with per-instance fragments carrying only their scan plan.
        let batch = TExecBatchPlanFragmentsParams::new(
            Some(fragment_params(None, Some(tpch_desc_table()))),
            Some(vec![
                fragment_params(Some(scan_plan(0, 0)), None),
                fragment_params(Some(scan_plan(1, 1)), None),
            ]),
        );
        let result = call_exec_batch_plan_fragments(
            PExecBatchPlanFragmentsRequest {
                attachment_protocol: Some("binary".to_string()),
            },
            serialize_binary(&batch),
        );

        assert_eq!(result.status.unwrap().status_code, TStatusCode::OK.0);
    }

    #[test]
    fn router_rejects_unknown_service_at_prpc_layer() {
        // Unknown services are rejected by the generated BRPC router before protobuf
        // request decoding reaches the concrete PInternalService implementation.
        let request = prpc::Request::new(
            "OtherService",
            methods::EXEC_PLAN_FRAGMENT,
            PExecPlanFragmentRequest {
                attachment_protocol: Some("binary".to_string()),
            }
            .encode_to_vec(),
            serialize_binary(&supported_fragment()),
        );

        let err = call_router(request).unwrap_err();

        assert!(err.to_string().contains("service name"));
    }

    #[test]
    fn exec_plan_fragment_executes_result_sink_and_fetch_data_drains_it() {
        // A root RESULT_SINK fragment is executed (stub) and buffered; fetch_data returns the
        // rows once, then reports end-of-stream. exec and fetch share one service so they share
        // the result store.
        let service = SiriusComputeNodeService::new();

        let mut params = supported_fragment();
        params.fragment.as_mut().unwrap().output_sink = Some(result_sink());
        params.params = Some(exec_params(TUniqueId::new(0, 1), TUniqueId::new(0, 7)));

        let exec = route(
            &service,
            methods::EXEC_PLAN_FRAGMENT,
            PExecPlanFragmentRequest {
                attachment_protocol: Some("binary".to_string()),
            }
            .encode_to_vec(),
            serialize_binary(&params),
        );
        let exec = PExecPlanFragmentResult::decode(exec.body.as_slice()).unwrap();
        assert_eq!(exec.status.status_code, TStatusCode::OK.0);

        // First fetch returns the buffered rows in the attachment, eos = false.
        let first = route(
            &service,
            methods::FETCH_DATA,
            fetch_request(0, 7),
            Vec::new(),
        );
        let first_result = PFetchDataResult::decode(first.body.as_slice()).unwrap();
        assert_eq!(first_result.status.status_code, TStatusCode::OK.0);
        assert_eq!(first_result.eos, Some(false));
        let batch = SiriusComputeNodeService::deserialize_binary::<TResultBatch>(&first.attachment)
            .unwrap();
        // The stub emits one row of "stub" per output column ("id", "name"); each is a MySQL
        // length-encoded string (len 4, then the bytes).
        assert_eq!(batch.rows.len(), 1);
        assert_eq!(
            batch.rows[0],
            vec![0x04, b's', b't', b'u', b'b', 0x04, b's', b't', b'u', b'b']
        );

        // Second fetch reports end-of-stream with no attachment.
        let second = route(
            &service,
            methods::FETCH_DATA,
            fetch_request(0, 7),
            Vec::new(),
        );
        let second_result = PFetchDataResult::decode(second.body.as_slice()).unwrap();
        assert_eq!(second_result.eos, Some(true));
        assert!(second.attachment.is_empty());
    }

    #[test]
    fn fetch_data_for_unknown_fragment_is_an_error() {
        // A poll for an id this CN never buffered must fail loudly, not look like an empty result.
        let service = SiriusComputeNodeService::new();
        let response = route(
            &service,
            methods::FETCH_DATA,
            fetch_request(0, 123),
            Vec::new(),
        );
        let result = PFetchDataResult::decode(response.body.as_slice()).unwrap();
        assert_eq!(result.status.status_code, TStatusCode::INTERNAL_ERROR.0);
        assert!(
            result.status.error_msgs[0].contains("no buffered result"),
            "{:?}",
            result.status.error_msgs
        );
        assert!(response.attachment.is_empty());
    }

    #[test]
    fn exec_batch_plan_fragments_buffers_result_sink_instance() {
        // The FE may dispatch the root via batch dispatch; it must also execute + buffer the
        // RESULT_SINK instance so fetch_data returns rows instead of a silent empty result.
        let service = SiriusComputeNodeService::new();
        let mut root = fragment_params(Some(scan_plan(0, 0)), None);
        root.fragment.as_mut().unwrap().output_sink = Some(result_sink());
        root.params = Some(exec_params(TUniqueId::new(0, 1), TUniqueId::new(0, 55)));
        let batch = TExecBatchPlanFragmentsParams::new(
            Some(fragment_params(None, Some(desc_table()))),
            Some(vec![root]),
        );

        let exec = route(
            &service,
            methods::EXEC_BATCH_PLAN_FRAGMENTS,
            PExecBatchPlanFragmentsRequest {
                attachment_protocol: Some("binary".to_string()),
            }
            .encode_to_vec(),
            serialize_binary(&batch),
        );
        let exec = PExecBatchPlanFragmentsResult::decode(exec.body.as_slice()).unwrap();
        assert_eq!(exec.status.unwrap().status_code, TStatusCode::OK.0);

        let fetched = route(
            &service,
            methods::FETCH_DATA,
            fetch_request(0, 55),
            Vec::new(),
        );
        let fetched_result = PFetchDataResult::decode(fetched.body.as_slice()).unwrap();
        assert_eq!(fetched_result.status.status_code, TStatusCode::OK.0);
        assert_eq!(fetched_result.eos, Some(false));
        let result_batch =
            SiriusComputeNodeService::deserialize_binary::<TResultBatch>(&fetched.attachment)
                .unwrap();
        assert_eq!(result_batch.rows.len(), 1);
    }

    #[test]
    fn cached_descriptor_reference_reuses_query_descriptor_table() {
        let service = SiriusComputeNodeService::new();
        let query_id = TUniqueId::new(4, 2);

        let mut initial = fragment_params(None, Some(desc_table()));
        initial.params = Some(exec_params(query_id.clone(), TUniqueId::new(4, 3)));
        service
            .resolve_descriptor_table(&initial)
            .expect("cache initial descriptor table");

        let cached = TDescriptorTable::new(None, Vec::new(), None, Some(true));
        let mut reference = fragment_params(None, Some(cached));
        reference.params = Some(exec_params(query_id, TUniqueId::new(4, 4)));
        let resolved = service
            .resolve_descriptor_table(&reference)
            .expect("resolve cached descriptor table");

        let desc = resolved.desc_tbl.expect("resolved descriptor table");
        assert_eq!(desc.slot_descriptors.unwrap().len(), 2);
        assert_eq!(desc.tuple_descriptors.len(), 1);
        assert_eq!(desc.table_descriptors.unwrap().len(), 1);
    }

    #[test]
    fn cached_descriptor_reference_requires_prior_query_table() {
        let service = SiriusComputeNodeService::new();
        let cached = TDescriptorTable::new(None, Vec::new(), None, Some(true));
        let mut reference = fragment_params(None, Some(cached));
        reference.params = Some(exec_params(TUniqueId::new(7, 1), TUniqueId::new(7, 2)));

        let err = service.resolve_descriptor_table(&reference).unwrap_err();
        assert!(err.contains("descriptor table cache miss"), "{err}");
    }

    #[test]
    fn a_dispatch_refused_before_it_runs_leaves_no_older_result_of_its_instance() {
        // An instance has a result that was not fetched. It is dispatched again, and the
        // dispatch is refused before anything runs: by its descriptor table, then by its sink.
        // A fetch must not get the rows of the first dispatch.
        let dispatch = |service: &SiriusComputeNodeService, params: &TExecPlanFragmentParams| {
            let reply = route(
                service,
                methods::EXEC_PLAN_FRAGMENT,
                PExecPlanFragmentRequest {
                    attachment_protocol: Some("binary".to_string()),
                }
                .encode_to_vec(),
                serialize_binary(params),
            );
            PExecPlanFragmentResult::decode(reply.body.as_slice())
                .unwrap()
                .status
                .status_code
        };
        let instance = TUniqueId::new(0, 31);
        let mut good = supported_fragment();
        good.fragment.as_mut().unwrap().output_sink = Some(result_sink());
        good.params = Some(exec_params(TUniqueId::new(0, 1), instance.clone()));
        let cached = TDescriptorTable::new(None, Vec::new(), None, Some(true));
        let mut no_table = fragment_params(None, Some(cached));
        no_table.fragment.as_mut().unwrap().output_sink = Some(result_sink());
        no_table.params = Some(exec_params(TUniqueId::new(9, 1), instance.clone()));
        let mut bad_sink = supported_fragment();
        bad_sink.fragment.as_mut().unwrap().output_sink =
            Some(result_sink_typed(TResultSinkType::STATISTIC));
        bad_sink.params = Some(exec_params(TUniqueId::new(0, 2), instance));
        for refused in [&no_table, &bad_sink] {
            let service = SiriusComputeNodeService::new();
            assert_eq!(dispatch(&service, &good), TStatusCode::OK.0);
            assert_eq!(dispatch(&service, refused), TStatusCode::INTERNAL_ERROR.0);
            let fetch = route(
                &service,
                methods::FETCH_DATA,
                fetch_request(0, 31),
                Vec::new(),
            );
            let result = PFetchDataResult::decode(fetch.body.as_slice()).unwrap();
            assert_eq!(result.status.status_code, TStatusCode::INTERNAL_ERROR.0);
            assert!(
                result.status.error_msgs[0].contains("no buffered result"),
                "{:?}",
                result.status.error_msgs
            );
            assert!(
                fetch.attachment.is_empty(),
                "the rows of the first dispatch were fetched"
            );
        }
        // A batch names every instance it holds before it works on any of them: when its first
        // instance is refused, the older result of a later one is not fetched either.
        let service = SiriusComputeNodeService::new();
        assert_eq!(dispatch(&service, &good), TStatusCode::OK.0);
        let mut first = bad_sink.clone();
        first.params = Some(exec_params(TUniqueId::new(0, 3), TUniqueId::new(0, 32)));
        let batch = TExecBatchPlanFragmentsParams::new(
            Some(fragment_params(None, Some(desc_table()))),
            Some(vec![first, good.clone()]),
        );
        let reply = route(
            &service,
            methods::EXEC_BATCH_PLAN_FRAGMENTS,
            PExecBatchPlanFragmentsRequest {
                attachment_protocol: Some("binary".to_string()),
            }
            .encode_to_vec(),
            serialize_binary(&batch),
        );
        let reply = PExecBatchPlanFragmentsResult::decode(reply.body.as_slice()).unwrap();
        assert_eq!(
            reply.status.unwrap().status_code,
            TStatusCode::INTERNAL_ERROR.0
        );
        let fetch = route(
            &service,
            methods::FETCH_DATA,
            fetch_request(0, 31),
            Vec::new(),
        );
        let result = PFetchDataResult::decode(fetch.body.as_slice()).unwrap();
        assert_eq!(result.status.status_code, TStatusCode::INTERNAL_ERROR.0);
        assert!(fetch.attachment.is_empty());
    }

    #[test]
    fn a_scan_of_a_lake_table_without_a_receipt_is_refused_with_its_class() {
        use crate::lake_host::ReceiptSource;
        use starrocks_plan_translator::{AssignmentReceipt, CnReason, HostConfig};

        /// A host that has no receipt, and remembers which tickets it was asked for.
        #[derive(Default)]
        struct Asked(Mutex<Vec<AttemptId>>);
        impl ReceiptSource for Asked {
            fn receipt_for(
                &self,
                attempt: &AttemptId,
                _: &TExecPlanFragmentParams,
            ) -> Option<Arc<AssignmentReceipt>> {
                self.0.lock().unwrap().push(*attempt);
                None
            }
        }
        /// An executor that must not be reached.
        #[derive(Debug)]
        struct Unreached;
        impl FragmentExecutor for Unreached {
            fn execute(&self, _: &TranslatedPlan) -> std::result::Result<FragmentResult, String> {
                panic!("a refused fragment was executed");
            }
            fn submit(&self, _: Submission) -> Completion {
                panic!("a refused fragment was submitted");
            }
            fn usage(&self) -> lake_submit::QueueUsage {
                lake_submit::QueueUsage {
                    submissions: 0,
                    submission_bytes: 0,
                    built_unrun: 0,
                    parked_bytes: 0,
                }
            }
        }

        let asked = Arc::new(Asked::default());
        let service = SiriusComputeNodeService::with_engine(
            Arc::new(Unreached),
            Arc::new(lake_submit::NoLakeCapability),
            false,
            LakeHost {
                config: HostConfig {
                    authorized_prefixes: vec!["s3://bucket/".to_string()],
                },
                epoch: 5,
                receipts: Some(asked.clone()),
            },
        );
        let mut params = supported_fragment();
        let plan = params.fragment.as_mut().unwrap();
        plan.output_sink = Some(result_sink());
        plan.plan.as_mut().unwrap().nodes[0].node_type = TPlanNodeType::HDFS_SCAN_NODE;
        params.params = Some(exec_params(TUniqueId::new(3, 4), TUniqueId::new(0, 41)));

        let reply = route(
            &service,
            methods::EXEC_PLAN_FRAGMENT,
            PExecPlanFragmentRequest {
                attachment_protocol: Some("binary".to_string()),
            }
            .encode_to_vec(),
            serialize_binary(&params),
        );
        let status = PExecPlanFragmentResult::decode(reply.body.as_slice())
            .unwrap()
            .status;
        assert_eq!(status.status_code, TStatusCode::NOT_IMPLEMENTED_ERROR.0);
        let refusal = "declared scan refused: unsupported, cn_lake_missing_evidence, phase 2";
        assert_eq!(status.error_msgs, [refusal]);
        // The host was asked once, for the ticket of the dispatch: its query and the epoch.
        assert_eq!(
            *asked.0.lock().unwrap(),
            [AttemptId {
                query_hi: 3,
                query_lo: 4,
                epoch: 5
            }]
        );
        // The refusal is the outcome of the instance: a fetch gets it.
        let fetch = route(
            &service,
            methods::FETCH_DATA,
            fetch_request(0, 41),
            Vec::new(),
        );
        let fetched = PFetchDataResult::decode(fetch.body.as_slice()).unwrap();
        assert_eq!(
            fetched.status.status_code,
            TStatusCode::NOT_IMPLEMENTED_ERROR.0
        );
        assert!(fetch.attachment.is_empty());
        assert_eq!(
            CnReason::MISSING_EVIDENCE.wire_token(),
            "cn_lake_missing_evidence"
        );
    }

    #[test]
    fn exec_plan_fragment_rejects_unsupported_result_sink_format() {
        // The encoder only emits MySQL text rows; a non-MySQL result sink must be rejected rather
        // than returned in the wrong wire format.
        let service = SiriusComputeNodeService::new();
        let mut params = supported_fragment();
        params.fragment.as_mut().unwrap().output_sink =
            Some(result_sink_typed(TResultSinkType::STATISTIC));
        params.params = Some(exec_params(TUniqueId::new(0, 1), TUniqueId::new(0, 9)));

        let response = route(
            &service,
            methods::EXEC_PLAN_FRAGMENT,
            PExecPlanFragmentRequest {
                attachment_protocol: Some("binary".to_string()),
            }
            .encode_to_vec(),
            serialize_binary(&params),
        );
        let result = PExecPlanFragmentResult::decode(response.body.as_slice()).unwrap();
        assert_eq!(result.status.status_code, TStatusCode::INTERNAL_ERROR.0);
        assert!(
            result.status.error_msgs[0].contains("not supported"),
            "{:?}",
            result.status.error_msgs
        );
    }

    fn fetch_request(hi: i64, lo: i64) -> Vec<u8> {
        PFetchDataRequest {
            finst_id: PUniqueId { hi, lo },
        }
        .encode_to_vec()
    }

    fn result_sink_typed(kind: TResultSinkType) -> TDataSink {
        TDataSink::new(
            TDataSinkType::RESULT_SINK,
            None,
            Some(TResultSink::new(Some(kind), None, None, None, None)),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }

    fn route(
        service: &SiriusComputeNodeService,
        method: &str,
        body: Vec<u8>,
        attachment: Vec<u8>,
    ) -> prpc::Response {
        // Route through a router built from a clone of `service`; the result store is shared via
        // `Arc`, so buffered results survive across the per-call router clones.
        let mut router = PInternalServiceRouter::new(service.clone());
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                router
                    .ready()
                    .await
                    .unwrap()
                    .call(prpc::Request::new(SERVICE_NAME, method, body, attachment))
                    .await
            })
            .unwrap()
    }

    fn result_sink() -> TDataSink {
        // Only the sink type is read today (is_result_sink); the per-sink payloads stay None.
        TDataSink::new(
            TDataSinkType::RESULT_SINK,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }

    fn exec_params(
        query_id: TUniqueId,
        fragment_instance_id: TUniqueId,
    ) -> TPlanFragmentExecParams {
        // Only the ids are needed to key the result store; scan ranges/senders stay empty.
        TPlanFragmentExecParams::new(
            query_id,
            fragment_instance_id,
            BTreeMap::new(),
            BTreeMap::new(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }

    fn call_exec_plan_fragment(
        request: PExecPlanFragmentRequest,
        attachment: Vec<u8>,
    ) -> PExecPlanFragmentResult {
        // Route through the generated Tower service so tests cover protobuf decoding,
        // method lookup, service dispatch, and response encoding.
        let response = call_router(prpc::Request::new(
            SERVICE_NAME,
            methods::EXEC_PLAN_FRAGMENT,
            request.encode_to_vec(),
            attachment,
        ))
        .unwrap();
        PExecPlanFragmentResult::decode(response.body.as_slice()).unwrap()
    }

    fn call_exec_batch_plan_fragments(
        request: PExecBatchPlanFragmentsRequest,
        attachment: Vec<u8>,
    ) -> PExecBatchPlanFragmentsResult {
        // Route batch requests through the same generated service path used by BRPC.
        let response = call_router(prpc::Request::new(
            SERVICE_NAME,
            methods::EXEC_BATCH_PLAN_FRAGMENTS,
            request.encode_to_vec(),
            attachment,
        ))
        .unwrap();
        PExecBatchPlanFragmentsResult::decode(response.body.as_slice()).unwrap()
    }

    fn call_router(request: prpc::Request) -> std::result::Result<prpc::Response, prpc::Error> {
        // The generated router is a Tower service; a tiny current-thread runtime is
        // enough because these tests do not spawn the service futures.
        let mut router = PInternalServiceRouter::new(SiriusComputeNodeService::new());
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async { router.ready().await.unwrap().call(request).await })
    }

    fn supported_fragment() -> TExecPlanFragmentParams {
        // Minimal single-node fragment with a descriptor table for direct translation.
        fragment_params(Some(scan_plan(0, 0)), Some(desc_table()))
    }

    fn fragment_params(
        plan: Option<TPlan>,
        desc_tbl: Option<TDescriptorTable>,
    ) -> TExecPlanFragmentParams {
        // Only the fields required by the translator are populated in these fixtures.
        TExecPlanFragmentParams {
            protocol_version: InternalServiceVersion::V1,
            fragment: Some(TPlanFragment {
                plan,
                output_exprs: None,
                output_sink: None,
                partition: TDataPartition::new(TPartitionType::UNPARTITIONED, None, None, None),
                min_reservation_bytes: None,
                initial_reservation_total_claims: None,
                query_global_dicts: None,
                load_global_dicts: None,
                cache_param: None,
                query_global_dict_exprs: None,
                group_execution_param: None,
            }),
            desc_tbl,
            params: None,
            coord: None,
            backend_num: None,
            query_globals: None,
            query_options: None,
            enable_profile: None,
            resource_info: None,
            import_label: None,
            db_name: None,
            load_job_id: None,
            load_error_hub_info: None,
            is_pipeline: None,
            pipeline_dop: None,
            per_scan_node_dop: None,
            workgroup: None,
            enable_resource_group: None,
            func_version: None,
            enable_shared_scan: None,
            is_stream_pipeline: None,
            adaptive_dop_param: None,
            group_execution_scan_dop: None,
            pred_tree_params: None,
            exec_stats_node_ids: None,
            arrow_flight_sql_version: None,
        }
    }

    fn scan_plan(node_id: i32, tuple_id: i32) -> TPlan {
        // Build a single-node scan plan so coverage is focused on one-node fragments first.
        TPlan::new(vec![scan_node(node_id, tuple_id)])
    }

    fn serialize_binary<T>(value: &T) -> Vec<u8>
    where
        T: TSerializable,
    {
        // Serialize fixtures exactly like FE BRPC attachments: thrift binary protocol bytes.
        let channel = TBufferChannel::with_capacity(0, 64 * 1024);
        let (_, write) = channel.clone().split().unwrap();
        let mut protocol = TBinaryOutputProtocol::new(write, true);
        value.write_to_out_protocol(&mut protocol).unwrap();
        channel.write_bytes()
    }

    fn scalar_type(primitive: TPrimitiveType) -> TTypeDesc {
        // Descriptor-table slots use StarRocks thrift scalar type descriptors.
        TTypeDesc::new(Some(vec![TTypeNode::new(
            TTypeNodeType::SCALAR,
            Some(TScalarType::new(primitive, None, None, None)),
            None,
            None,
        )]))
    }

    fn slot(id: i32, tuple_id: i32, column_pos: i32, name: &str, ty: TTypeDesc) -> TSlotDescriptor {
        // Materialized slots define the output schema visible to the translator.
        TSlotDescriptor::new(
            Some(id),
            Some(tuple_id),
            Some(ty),
            Some(column_pos),
            None,
            None,
            None,
            Some(name.to_string()),
            None,
            Some(true),
            Some(true),
            Some(true),
            None,
            None,
        )
    }

    fn table_descriptor(id: i64, db: &str, name: &str, num_cols: i32) -> TTableDescriptor {
        // HDFS table descriptors are enough for the translator to recover table names.
        TTableDescriptor::new(
            id,
            TTableType::HDFS_TABLE,
            num_cols,
            0,
            name.to_string(),
            db.to_string(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }

    fn desc_table() -> TDescriptorTable {
        // Generic descriptor table for the single-fragment smoke test.
        TDescriptorTable::new(
            Some(vec![
                slot(1, 0, 0, "id", scalar_type(TPrimitiveType::BIGINT)),
                slot(2, 0, 1, "name", scalar_type(TPrimitiveType::VARCHAR)),
            ]),
            vec![TTupleDescriptor::new(Some(0), None, None, Some(100), None)],
            Some(vec![table_descriptor(100, "tpch", "users", 2)]),
            None,
        )
    }

    fn tpch_desc_table() -> TDescriptorTable {
        // Two TPCH tables let the batch test exercise multiple one-node scan fragments.
        TDescriptorTable::new(
            Some(vec![
                slot(1, 0, 0, "l_orderkey", scalar_type(TPrimitiveType::BIGINT)),
                slot(2, 0, 1, "l_quantity", scalar_type(TPrimitiveType::DOUBLE)),
                slot(3, 1, 0, "o_orderkey", scalar_type(TPrimitiveType::BIGINT)),
                slot(4, 1, 1, "o_orderdate", scalar_type(TPrimitiveType::DATE)),
            ]),
            vec![
                TTupleDescriptor::new(Some(0), None, None, Some(100), None),
                TTupleDescriptor::new(Some(1), None, None, Some(101), None),
            ],
            Some(vec![
                table_descriptor(100, "tpch", "lineitem", 2),
                table_descriptor(101, "tpch", "orders", 2),
            ]),
            None,
        )
    }

    fn scan_node(node_id: i32, tuple_id: i32) -> TPlanNode {
        // File scan nodes are currently a supported translator surface.
        TPlanNode::new(
            node_id,
            TPlanNodeType::FILE_SCAN_NODE,
            0,
            -1,
            vec![tuple_id],
            Vec::new(),
            Some(Vec::new()),
            false,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(TFileScanNode::new(tuple_id, None, None, None)),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }
}
