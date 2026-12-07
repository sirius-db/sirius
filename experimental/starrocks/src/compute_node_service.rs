use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::deadlines::{self, Deadline, Deadlines};
use crate::exchange_mode::{
    EndOwed, ExchangeMode, ExchangeQueries, ExchangeWorld, exchange_query_number,
};
#[cfg(test)]
use crate::fragment_executor::StubExecutor;
use crate::fragment_executor::{
    ExchangeEdges, ExchangeOutput, ExchangeRouting, FragmentExecutor, FragmentRun, QueryGroup,
};
use crate::proto::starrocks::{
    PCancelPlanFragmentRequest, PCancelPlanFragmentResult, PExecBatchPlanFragmentsRequest,
    PExecBatchPlanFragmentsResult, PExecPlanFragmentRequest, PExecPlanFragmentResult,
    PFetchDataRequest, PFetchDataResult, PGetFileSchemaRequest, PGetFileSchemaResult,
    PSlotDescriptor, StatusPb, p_internal_service_brpc::PInternalService,
};
use crate::recent_queries::{self, ENDED_NORMALLY, QueryEnds, RecentQueries};
use crate::result_encoder::{self, ThriftBinary};
use crate::result_store::{FragmentInstanceId, ResultStore};
use starrocks_plan_translator::{ExchangeInput, PlanTranslator, TranslatedPlan};
use starrocks_thrift::{
    data_sinks::{TDataSinkType, TDataStreamSink, TPlanFragmentDestination, TResultSinkType},
    descriptors::TDescriptorTable,
    internal_service::{
        TExecBatchPlanFragmentsParams, TExecPlanFragmentParams, TGetFileSchemaRequest,
    },
    partitions::TPartitionType,
    plan_nodes::{TFileFormatType, TPlanNodeType},
    status_code::TStatusCode,
    types::TNetworkAddress,
};
use thrift::{
    protocol::{TBinaryInputProtocol, TSerializable},
    transport::TBufferChannel,
};
use tracing::{info, instrument, warn};

/// How often the deadline watcher checks for queries whose time is up.
const DEADLINE_TICK: Duration = Duration::from_millis(100);

/// How much longer than its query's deadline a `fetch_data` waits, so the deadline's purge, not
/// the wait, is what fails it, with the timeout as its cause.
const DEADLINE_GRACE: Duration = Duration::from_secs(5);

/// Bounds a `fetch_data` wait on a result fragment whose exchange senders never finish, when the
/// query has no timeout. Short under test, so a readiness regression fails a test instead of
/// hanging it for ten minutes.
const RESULT_WAIT: Duration = Duration::from_secs(if cfg!(test) { 5 } else { 600 });

/// Sirius compute-node implementation of StarRocks PInternalService.
///
/// Plan-fragment translation is the first implemented RPC path; future
/// compute-node tasks should land here behind the generated service facade.
#[derive(Clone, Debug)]
pub(crate) struct SiriusComputeNodeService {
    /// Reusable StarRocks thrift-to-Substrait fragment translator.
    translator: PlanTranslator,
    /// Runs translated fragments, returning a result fragment's Arrow batches. Production injects
    /// the GPU-backed `SiriusEngine` (via [`with_executor`](Self::with_executor)); tests use a
    /// stub.
    executor: Arc<dyn FragmentExecutor>,
    /// Buffers executed-fragment results for FE `fetch_data` collection. Shared across BRPC
    /// connections so a `fetch_data` poll sees what an `exec_plan_fragment` buffered.
    results: Arc<ResultStore>,
    /// Descriptor tables retained for StarRocks's per-query cache protocol, by query. Dropped
    /// when the query ends here; otherwise kept for the window that ended queries are.
    descriptor_tables: Arc<Mutex<RecentQueries<TDescriptorTable>>>,
    /// How each recent query ended on this CN.
    ends: Arc<QueryEnds>,
    /// Each query's deadline on this CN, from its query timeout.
    deadlines: Arc<Deadlines>,
    /// Fragments accepted in exchange mode whose threads have not finished.
    fragments_running: Arc<AtomicUsize>,
    /// Exchange mode, when the CN was started with exchange peers: fragments exchange through
    /// the engine's exchange.
    exchange: Option<Arc<ExchangeMode>>,
    /// Survey mode (`SIRIUS_CN_TRANSLATE_ONLY` is set): every fragment is accepted and
    /// translated, and none runs.
    translate_only: bool,
    /// Where each received fragment and its translated plan are written
    /// (`SIRIUS_CN_DUMP_FRAGMENTS`), when set.
    dump_dir: Option<PathBuf>,
}

/// At most this many queries' descriptor tables are cached; past it the oldest is dropped.
const CACHED_DESCRIPTOR_TABLES: usize = 4096;

/// A cancel from the FE, as the CN acts on it.
#[derive(Debug)]
struct Cancel {
    /// A normal end (QUERY_FINISHED, LIMIT_REACH): the query succeeded.
    finished: bool,
    /// The FE's reason, for logs.
    reason: &'static str,
    /// What the query's refusals say: the FE's error message when it sent one.
    error: String,
}

impl Cancel {
    fn of(request: &PCancelPlanFragmentRequest) -> Self {
        use crate::proto::starrocks::PPlanFragmentCancelReason as Reason;
        let reason = request
            .cancel_reason
            .and_then(|reason| Reason::try_from(reason).ok());
        let finished = matches!(reason, Some(Reason::QueryFinished | Reason::LimitReach));
        if finished {
            let reason = reason.map_or("UNSET", |reason| reason.as_str_name());
            return Self {
                finished,
                reason,
                error: format!("{ENDED_NORMALLY} ({reason})"),
            };
        }
        let described = match reason {
            Some(Reason::QueryFinished | Reason::LimitReach) => unreachable!("handled above"),
            Some(Reason::UserCancel) => "the user cancelled the query",
            Some(Reason::Timeout) => "the query timed out",
            Some(Reason::InternalError) | None => "the FE cancelled the query",
        };
        let message = request
            .error_message
            .as_deref()
            .filter(|message| !message.is_empty())
            .unwrap_or(described);
        Self {
            finished,
            reason: reason.map_or("UNSET", |reason| reason.as_str_name()),
            error: format!("query cancelled: {message}"),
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
        Self {
            translator: PlanTranslator::new(),
            executor,
            results: Arc::new(ResultStore::default()),
            descriptor_tables: Arc::new(Mutex::new(RecentQueries::new(
                recent_queries::REMEMBER_FOR,
                CACHED_DESCRIPTOR_TABLES,
            ))),
            ends: Arc::default(),
            deadlines: Arc::default(),
            fragments_running: Arc::default(),
            exchange: None,
            translate_only: std::env::var_os("SIRIUS_CN_TRANSLATE_ONLY").is_some(),
            dump_dir: std::env::var("SIRIUS_CN_DUMP_FRAGMENTS")
                .ok()
                .map(PathBuf::from),
        }
    }

    /// Puts the CN in exchange mode as a worker of `world`, when it has one.
    pub(crate) fn on_exchange(mut self, world: Option<ExchangeWorld>) -> Self {
        self.exchange = world.map(|world| {
            info!(
                worker = world.worker(),
                peers = ?world.peers(),
                "exchange mode: fragments exchange through the engine"
            );
            Arc::new(ExchangeMode {
                world,
                queries: ExchangeQueries::default(),
            })
        });
        self
    }
}

/// The brpc endpoint of the CN advertising `host:port`, as the FE names it in a sink destination:
/// with the host resolved to an IP.
pub(crate) fn brpc_address(host: &str, port: u16) -> TNetworkAddress {
    TNetworkAddress::new(resolve_ip(host), i32::from(port))
}

/// Resolves `host` the way the FE does (Java prefers IPv4), or returns it unchanged if it doesn't
/// resolve; an IP literal comes back as is.
fn resolve_ip(host: &str) -> String {
    use std::net::ToSocketAddrs;
    let Ok(addrs) = (host, 0).to_socket_addrs() else {
        return host.to_string();
    };
    let addrs: Vec<_> = addrs.map(|addr| addr.ip()).collect();
    addrs
        .iter()
        .find(|ip| ip.is_ipv4())
        .or(addrs.first())
        .map_or_else(|| host.to_string(), ToString::to_string)
}

impl PInternalService for SiriusComputeNodeService {
    /// Handles a single FE-dispatched plan fragment thrift attachment. A RESULT_SINK fragment
    /// runs now and buffers its rows for `fetch_data`. In exchange mode every fragment returns OK
    /// once accepted and runs on its own thread, exchanging through the engine.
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
            Ok(Ok(())) => Self::ok_status(),
            Ok(Err(status)) => status,
            Err(join_err) => {
                Self::internal_error(format!("fragment execution task panicked: {join_err}"))
            }
        };
        Ok(Self::exec_plan_result(status).into())
    }

    /// Handles FE batch fragment dispatch: processes every per-instance fragment as
    /// `exec_plan_fragment` does.
    #[instrument(skip_all)]
    async fn exec_batch_plan_fragments(
        &self,
        request: PExecBatchPlanFragmentsRequest,
        attachment: Vec<u8>,
    ) -> Result<crate::prpc::Reply<PExecBatchPlanFragmentsResult>, crate::prpc::Error> {
        // Like `exec_plan_fragment`, an instance can run a fragment on the GPU, so offload to a
        // blocking worker rather than blocking the BRPC current-thread runtime.
        let protocol = request.attachment_protocol;
        let service = self.clone();
        let outcome = tokio::task::spawn_blocking(move || {
            service.translate_batch_attachment(protocol.as_deref(), &attachment)
        })
        .await;
        let status = match outcome {
            Ok(Ok(())) => Self::ok_status(),
            Ok(Err(status)) => status,
            Err(join_err) => Self::internal_error(format!(
                "batch fragment execution task panicked: {join_err}"
            )),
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
        // The request names only the instance: its query is the one its result slot was made for.
        let query = self.results.query_of(id);
        // An unknown id is an error, not EOS: it means this CN never buffered a result for the
        // fragment the FE is polling (wrong id, or a dispatch/result-sink path that did not run),
        // and StarRocks treats a missing result buffer as a failure rather than an empty result.
        // A result fragment still waiting on its exchange inputs blocks, so wait off the runtime.
        let results = self.results.clone();
        let wait = query
            .and_then(|query| self.deadlines.remaining(query))
            .map_or(RESULT_WAIT, |left| left + DEADLINE_GRACE);
        let outcome = tokio::task::spawn_blocking(move || results.take_next(id, wait))
            .await
            .unwrap_or_else(|join_err| Err(format!("fetch_data wait task panicked: {join_err}")));
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(err) => {
                return Ok(Self::fetch_data_result(Self::internal_error(err), 0, true).into());
            }
        };
        if outcome.eos
            && let Some(query) = query
        {
            self.ends.delivered(query);
            self.deadlines.end(query);
            self.forget_descriptor_table(query);
            // The last row left, so every fragment of the query has sent all of its own.
            self.end_exchange_query(query, None);
        }
        match outcome.batch {
            Some(batch) => match batch.to_binary() {
                Ok(bytes) => Ok(crate::prpc::Reply::with_attachment(
                    Self::fetch_data_result(Self::ok_status(), outcome.packet_seq, outcome.eos),
                    bytes,
                )),
                Err(err) => Ok(Self::fetch_data_result(
                    Self::internal_error(err),
                    outcome.packet_seq,
                    true,
                )
                .into()),
            },
            None => Ok(
                Self::fetch_data_result(Self::ok_status(), outcome.packet_seq, outcome.eos).into(),
            ),
        }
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

    /// Handles the FE's cancel of a failed or finished query. The FE sends one per instance it
    /// still thinks is running, each naming the query, so the first ends the whole query here and
    /// the rest only count. A normal end (QUERY_FINISHED, LIMIT_REACH) ends it quietly; any other
    /// reason fails it. A cancel that names no query, for an instance with no result slot here,
    /// is refused, as the BE refuses it: nothing says which query it is.
    #[instrument(skip_all)]
    async fn cancel_plan_fragment(
        &self,
        request: PCancelPlanFragmentRequest,
        _attachment: Vec<u8>,
    ) -> Result<crate::prpc::Reply<PCancelPlanFragmentResult>, crate::prpc::Error> {
        // The instance id says nothing of the query: the FE's query-wide cancel sends a dummy
        // one (`ExecutionDAG.cancelQueryContext`).
        let instance = FragmentInstanceId::from(&request.finst_id);
        let named = request.query_id.as_ref().map(FragmentInstanceId::from);
        let Some(query) = named.or_else(|| self.results.query_of(instance)) else {
            warn!(%instance, "refusing a cancel that names no query");
            return Ok(PCancelPlanFragmentResult {
                status: Self::internal_error(
                    "cancel_plan_fragment must provide query_id in request, upgrade FE",
                ),
            }
            .into());
        };
        let cancel = Cancel::of(&request);
        // Recorded before replying, so a fragment of the query that arrives while the purge below
        // is still queued is already refused.
        let cancels = self.ends.cancel(query, &cancel.error);
        if cancels > 1 {
            info!(%query, cancels, reason = cancel.reason, "the FE cancelled a query again");
            return Ok(PCancelPlanFragmentResult {
                status: Self::ok_status(),
            }
            .into());
        }
        if cancel.finished {
            info!(%query, reason = cancel.reason, "the FE ended a finished query");
        } else {
            warn!(%query, reason = cancel.reason, error = cancel.error, "the FE cancelled a failed query");
        }
        // It polls no more: its delivered result slots can go now.
        self.results.forget_delivered(query);
        let service = self.clone();
        tokio::task::spawn_blocking(move || {
            if cancel.finished {
                service.release_query(query, &cancel.error);
            } else {
                service.fail_and_purge(query, &cancel.error);
            }
        });
        Ok(PCancelPlanFragmentResult {
            status: Self::ok_status(),
        }
        .into())
    }
}

impl SiriusComputeNodeService {
    /// Deserializes one binary-thrift TExecPlanFragmentParams attachment and processes it.
    fn exec_single_attachment(
        &self,
        protocol: Option<&str>,
        attachment: &[u8],
    ) -> std::result::Result<(), StatusPb> {
        Self::ensure_binary_protocol(protocol).map_err(Self::internal_error)?;
        let params =
            Self::deserialize_binary::<TExecPlanFragmentParams>(attachment).map_err(|err| {
                Self::internal_error(format!(
                    "failed to deserialize TExecPlanFragmentParams: {err}"
                ))
            })?;
        self.process_fragment(&params)
            .map_err(|err| self.dispatch_error(&params, err))
    }

    /// The status a failed dispatch of `params` replies with. Once the FE ended the query (it
    /// cancelled it, or this CN delivered its last row), the refusal is CANCELLED, which the FE
    /// ignores after a successful query, rather than an error that would fail or retry a query
    /// that already returned its rows.
    fn dispatch_error(&self, params: &TExecPlanFragmentParams, err: String) -> StatusPb {
        match Self::query_id(params) {
            Some(query) if self.ends.ended_by_fe(query) => Self::cancelled(err),
            _ => Self::internal_error(err),
        }
    }

    /// Runs one fragment, or in exchange mode accepts it to run on its own thread. A RESULT_SINK
    /// buffers its rows for later `fetch_data`. Shared by single and batch dispatch so both paths
    /// produce fetchable results for a RESULT_SINK instance. A failure fails the query here.
    fn process_fragment(
        &self,
        params: &TExecPlanFragmentParams,
    ) -> std::result::Result<(), String> {
        // A fragment of a query that already ended here, failed or cancelled, never runs: a cancel
        // can overtake its dispatch.
        if let (Some(query), Some(instance)) =
            (Self::query_id(params), Self::fragment_instance_id(params))
            && let Some(cause) = self.ends.cause(query)
        {
            info!(%instance, %cause, "refusing a fragment of a query that already ended");
            return Err(format!(
                "{cause} (fragment instance {instance} came after its query ended)"
            ));
        }
        self.start_deadline(params);
        let result = self.run_or_accept(params);
        if let Err(err) = &result
            && let Some(query) = Self::query_id(params)
        {
            self.fail_and_purge(query, err);
        }
        result
    }

    /// In exchange mode, accepts the fragment to run on the engine's exchange. Otherwise only a
    /// fragment with no exchange runs: a RESULT_SINK, inside its dispatch call.
    fn run_or_accept(&self, params: &TExecPlanFragmentParams) -> std::result::Result<(), String> {
        let params = self.resolve_descriptor_table(params)?;
        let dump_seq = self.dump_fragment(&params);
        // Survey mode: accept every fragment so the FE dispatches (and we dump) the whole
        // plan even when translation fails. Queries still fail at fetch_data.
        if self.translate_only {
            // In exchange mode a fragment's exchange nodes translate as the streams they run as.
            let receives = match &self.exchange {
                Some(_) => Self::receiver_exchanges(&params),
                None => Ok(Vec::new()),
            };
            let translated = receives.and_then(|receives| {
                let streams = Self::stream_inputs(&receives);
                self.translate_fragment_logged(&params, &streams, dump_seq)
            });
            if let Err(err) = translated {
                warn!(error = %err, "translate-only mode: accepting untranslatable fragment");
            }
            return Ok(());
        }
        if let Some(exchange) = &self.exchange {
            return self.accept_on_exchange(exchange, params, dump_seq);
        }
        let translated = self.translate_fragment_logged(&params, &[], dump_seq)?;
        // Other sinks (e.g. a DATA_STREAM_SINK feeding another fragment) are translate-only.
        if !Self::is_mysql_result_sink(&params)? {
            return Ok(());
        }
        self.execute_on_exchange(&params, &translated, None)
    }

    /// Exchange mode: translates `params`' fragment without waiting for its senders, and runs it
    /// on its own thread with its exchange nodes and its stream sink as edges on the engine's
    /// exchange. The dispatch reply carries what fails before the run. A run that fails fails the
    /// query on every worker, so the FE reads the failure from `fetch_data`, as it does a
    /// RESULT_SINK's rows.
    fn accept_on_exchange(
        &self,
        exchange: &ExchangeMode,
        params: TExecPlanFragmentParams,
        dump_seq: Option<u64>,
    ) -> std::result::Result<(), String> {
        let exec = params
            .params
            .as_ref()
            .ok_or_else(|| "fragment is missing execution params".to_string())?;
        let id = FragmentInstanceId::from(&exec.fragment_instance_id);
        let query = FragmentInstanceId::from(&exec.query_id);
        let receives = Self::receiver_exchanges(&params)?;
        let streams = Self::stream_inputs(&receives);
        let translated = self.translate_fragment_logged(&params, &streams, dump_seq)?;
        let returns_rows = Self::is_mysql_result_sink(&params)?;
        let output = if returns_rows {
            None
        } else {
            Some(Self::exchange_output(
                &exchange.world,
                &params,
                &translated,
            )?)
        };
        let inputs = receives
            .into_iter()
            .map(|(node_id, senders)| {
                let senders = u32::try_from(senders).map_err(|_| {
                    format!("EXCHANGE_NODE {node_id} has too many senders: {senders}")
                })?;
                Ok((node_id, senders))
            })
            .collect::<std::result::Result<Vec<_>, String>>()?;
        // A fragment with no edge runs as it does outside exchange mode, off the dispatch call.
        let edges = (!inputs.is_empty() || output.is_some()).then(|| ExchangeEdges {
            query: exchange_query_number(query),
            inputs,
            output,
        });
        if edges.is_some() {
            // Refused in the dispatch reply: without the count the engine's group of the query
            // would not know when it is complete.
            Self::query_group(&params)?;
        }
        if let Some(edges) = &edges {
            exchange.queries.accept(query, edges)?;
            // A purge since the check at dispatch already ended the query on the exchange, where
            // this fragment would now wait for rows that never come.
            if let Some(cause) = self.ends.cause(query) {
                self.finished_on_exchange(exchange, query);
                return Err(format!(
                    "{cause} (fragment instance {id} came after its query ended)"
                ));
            }
        }
        if returns_rows {
            self.results.reserve(id, query);
        }
        info!(instance = %id, ?edges, "accepted a fragment in exchange mode");

        // Shared with the thread, so a failed spawn leaves the fragment here to run inline.
        let pending = Arc::new(Mutex::new(Some((params, translated, edges))));
        let (service, thread_pending) = (self.clone(), Arc::clone(&pending));
        self.fragments_running.fetch_add(1, Ordering::SeqCst);
        let spawned = std::thread::Builder::new()
            .name("exchange-fragment".to_string())
            .spawn(move || {
                if let Some((params, translated, edges)) = take_pending(&thread_pending) {
                    service.run_on_exchange(&params, &translated, edges);
                }
            });
        if let Err(err) = spawned {
            warn!(error = %err, "cannot spawn a fragment thread; running the fragment inline");
            if let Some((params, translated, edges)) = take_pending(&pending) {
                self.run_on_exchange(&params, &translated, edges);
            }
        }
        Ok(())
    }

    /// Exchange mode: each exchange node of `receives` as the stream its fragment reads. Named by
    /// position: the senders, which have the names, may not have been translated anywhere yet.
    fn stream_inputs(receives: &[(i32, usize)]) -> Vec<ExchangeInput> {
        receives
            .iter()
            .map(|(node_id, _)| ExchangeInput {
                node_id: *node_id,
                stream_view: format!("sirius_stream_{node_id}"),
                names: None,
            })
            .collect()
    }

    /// Exchange mode: where sender fragment `params` sends its output, as an edge on the
    /// engine's exchange. Destination `i` is worker `target_workers[i]`, so it takes partition `i`.
    fn exchange_output(
        world: &ExchangeWorld,
        params: &TExecPlanFragmentParams,
        translated: &TranslatedPlan,
    ) -> std::result::Result<ExchangeOutput, String> {
        let (stream_sink, destinations) = Self::stream_sink(params)?;
        let (broadcast, hash_keys) = Self::sink_mode(
            stream_sink.output_partition.type_,
            destinations.len(),
            translated.output_partition_columns.as_ref(),
        )?;
        let target_workers = destinations
            .iter()
            .map(|destination| {
                let id = FragmentInstanceId::from(&destination.fragment_instance_id);
                let address = destination.brpc_server.as_ref().ok_or_else(|| {
                    format!(
                        "DATA_STREAM_SINK destination for fragment instance {id} has no \
                         brpc_server address"
                    )
                })?;
                world.worker_of(address).ok_or_else(|| {
                    format!(
                        "DATA_STREAM_SINK destination {}:{} for fragment instance {id} is not in \
                         --brpc-peers, so it has no worker on the exchange",
                        address.hostname, address.port
                    )
                })
            })
            .collect::<std::result::Result<Vec<_>, String>>()?;
        let routing = match (broadcast, hash_keys.is_empty()) {
            (true, _) => ExchangeRouting::Broadcast,
            (false, true) => ExchangeRouting::Gather,
            (false, false) => ExchangeRouting::Hash(hash_keys),
        };
        Ok(ExchangeOutput {
            node_id: stream_sink.dest_node_id,
            routing,
            target_workers,
        })
    }

    /// Exchange mode: runs fragment `params` off the dispatch path. A failure fails the query
    /// here, which also fails it on every other worker.
    fn run_on_exchange(
        &self,
        params: &TExecPlanFragmentParams,
        translated: &TranslatedPlan,
        edges: Option<ExchangeEdges>,
    ) {
        let query = Self::query_id(params);
        let on_exchange = edges.is_some();
        self.contain_panic(query, || {
            if let Err(err) = self.execute_on_exchange(params, translated, edges) {
                warn!(error = %err, "a fragment on the engine's exchange failed");
                if let Some(query) = query {
                    self.fail_and_purge(query, &err);
                }
            }
        });
        if let (Some(exchange), Some(query), true) = (&self.exchange, query, on_exchange) {
            self.finished_on_exchange(exchange, query);
        }
        self.fragments_running.fetch_sub(1, Ordering::SeqCst);
    }

    /// Exchange mode: a fragment of `query` accepted on the exchange will run no more. The last
    /// one of a query that is over here ends it on the exchange.
    fn finished_on_exchange(&self, exchange: &ExchangeMode, query: FragmentInstanceId) {
        if exchange.queries.finished(query) {
            let number = exchange_query_number(query);
            info!(%query, number, "the last fragment of a query that is over finished");
            self.executor.end_exchange_query(number);
        }
    }

    /// Runs `work` off the dispatch path for `query`. A panic in it fails the query on this CN as
    /// an error would.
    fn contain_panic(&self, query: Option<FragmentInstanceId>, work: impl FnOnce()) {
        let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)) else {
            return;
        };
        let error = format!("a fragment panicked: {}", panic_message(panic.as_ref()));
        warn!(error, "failing the panicked fragment's query");
        if let Some(query) = query {
            self.fail_and_purge(query, &error);
        }
    }

    /// Runs one fragment, with `edges` on the engine's exchange in exchange mode. A RESULT_SINK
    /// buffers its rows for `fetch_data`; a DATA_STREAM_SINK's rows are sent by the time the run
    /// returns.
    fn execute_on_exchange(
        &self,
        params: &TExecPlanFragmentParams,
        translated: &TranslatedPlan,
        edges: Option<ExchangeEdges>,
    ) -> std::result::Result<(), String> {
        let group = match &edges {
            Some(_) => Some(Self::query_group(params)?),
            None => None,
        };
        let result = self.executor.run_fragment(FragmentRun {
            plan: translated,
            query: Self::query_id(params),
            exchange: edges,
            group,
        })?;
        if !Self::is_mysql_result_sink(params)? {
            return Ok(());
        }
        let (Some(id), Some(query)) = (Self::fragment_instance_id(params), Self::query_id(params))
        else {
            return Err("RESULT_SINK fragment is missing a fragment_instance_id".to_string());
        };
        let result = result.ok_or_else(|| "result fragment returned no rows".to_string())?;
        let packets = result_encoder::MysqlResultEncoder::encode(
            &result.batches,
            result_encoder::MAX_PACKET_BYTES,
        )?;
        self.results.insert(id, query, packets);
        Ok(())
    }

    /// Exchange mode: the engine's query group of `params`' fragment. Its fragments on this CN
    /// are the FE's `instances_number`, and it stops at the FE's query timeout.
    fn query_group(params: &TExecPlanFragmentParams) -> std::result::Result<QueryGroup, String> {
        let instances = params
            .params
            .as_ref()
            .and_then(|exec| exec.instances_number);
        let expected_members = instances
            .and_then(|count| u32::try_from(count).ok())
            .filter(|count| *count > 0)
            .ok_or_else(|| {
                format!(
                    "the FE sent instances_number {instances:?} with a fragment on the exchange; \
                     it must say how many fragments of the query this CN gets"
                )
            })?;
        let timeout = deadlines::query_timeout(
            params
                .query_options
                .as_ref()
                .and_then(|options| options.query_timeout),
        );
        Ok(QueryGroup {
            expected_members,
            timeout_ms: timeout.map_or(0, |timeout| timeout.as_millis() as u64),
        })
    }

    /// Exchange mode: `query` is over on this CN, so it fails on every worker when `failure` says
    /// why, and the engine drops what its exchange keeps for it once none of its fragments runs
    /// here: now, or when the last of them finishes. The end drops the abort too, so a fragment
    /// still running at the end would never see the abort, and run on. Once per query, and only
    /// for one with fragments on the exchange here.
    fn end_exchange_query(&self, query: FragmentInstanceId, failure: Option<&str>) {
        let Some(exchange) = &self.exchange else {
            return;
        };
        let number = exchange_query_number(query);
        let abort = || {
            if let Some(reason) = failure {
                self.executor.abort_exchange_query(number, reason);
            }
        };
        let Some(owed) = exchange.queries.end(query, abort) else {
            return;
        };
        info!(%query, number, failure, ?owed, "a query is over on the engine's exchange");
        if owed == EndOwed::Now {
            self.executor.end_exchange_query(number);
        }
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
        let mut cache = self
            .descriptor_tables
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if Self::is_cached_reference(desc) {
            resolved.desc_tbl = Some(
                cache
                    .get(query_id)
                    .cloned()
                    .ok_or_else(|| format!("descriptor table cache miss for query {query_id}"))?,
            );
        } else {
            *cache.get_or_insert_with(query_id, || desc.clone()) = desc.clone();
        }
        Ok(resolved)
    }

    /// Drops `query`'s cached descriptor table: nothing of it runs here any more.
    fn forget_descriptor_table(&self, query: FragmentInstanceId) {
        self.descriptor_tables
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(query);
    }

    /// Writes the received fragment params to `$SIRIUS_CN_DUMP_FRAGMENTS/fragment-<seq>.txt`
    /// (debug format) for offline plan analysis. No-op when the variable is unset.
    fn dump_fragment(&self, params: &TExecPlanFragmentParams) -> Option<u64> {
        let dir = self.dump_dir.as_ref()?;
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("fragment-{seq:04}.txt"));
        if let Err(err) = std::fs::write(&path, format!("{params:#?}")) {
            warn!(error = %err, path = %path.display(), "failed to dump fragment params");
        }
        Some(seq)
    }

    /// True for the empty table, marked `is_cached`, that StarRocks sends in place of a
    /// descriptor table it already sent for the query.
    fn is_cached_reference(desc: &TDescriptorTable) -> bool {
        desc.is_cached == Some(true)
            && desc.slot_descriptors.as_ref().is_none_or(Vec::is_empty)
            && desc.tuple_descriptors.is_empty()
            && desc.table_descriptors.as_ref().is_none_or(Vec::is_empty)
    }

    /// `params`' DATA_STREAM_SINK with its destinations, or why this CN cannot serve the sink.
    fn stream_sink(
        params: &TExecPlanFragmentParams,
    ) -> std::result::Result<(&TDataStreamSink, &[TPlanFragmentDestination]), String> {
        // Fail closed: without a sink nothing reaches the receiver, which would wait forever.
        let sink = params
            .fragment
            .as_ref()
            .and_then(|fragment| fragment.output_sink.as_ref())
            .ok_or_else(|| "fragment carries no output sink".to_string())?;
        if sink.type_ != TDataSinkType::DATA_STREAM_SINK {
            return Err(format!("output sink {:?} is not supported", sink.type_));
        }
        let stream_sink = sink.stream_sink.as_ref().ok_or_else(|| {
            "DATA_STREAM_SINK fragment carries no stream_sink payload".to_string()
        })?;
        if stream_sink.limit.is_some_and(|limit| limit >= 0) {
            return Err("data stream sink limits are not supported".to_string());
        }
        let destinations = params
            .params
            .as_ref()
            .and_then(|exec| exec.destinations.as_deref())
            .filter(|destinations| !destinations.is_empty())
            .ok_or_else(|| "DATA_STREAM_SINK fragment has no destinations".to_string())?;
        Ok((stream_sink, destinations))
    }

    /// How a sink to `destinations` fans out: whether it broadcasts, and its hash key columns
    /// (empty unless hash-partitioned). One destination is a gather whatever the partition type.
    /// The translator has already refused hash keys that are not bare slot refs.
    fn sink_mode(
        partition: TPartitionType,
        destinations: usize,
        partition_columns: Option<&Vec<usize>>,
    ) -> std::result::Result<(bool, Vec<usize>), String> {
        let hash_keys = match partition {
            _ if destinations == 1 => Vec::new(),
            TPartitionType::UNPARTITIONED => Vec::new(),
            TPartitionType::HASH_PARTITIONED => partition_columns.cloned().ok_or_else(|| {
                "a hash-partitioned data stream sink translated without partition key columns"
                    .to_string()
            })?,
            other => {
                return Err(format!(
                    "a data stream sink with {destinations} destinations carries partition type \
                     {other:?}, which this CN does not support"
                ));
            }
        };
        Ok((destinations > 1 && hash_keys.is_empty(), hash_keys))
    }

    /// Fails `query` on this CN: its waiting result slots report `error`, its later fragments
    /// are refused with it, and in exchange mode it fails on every worker. Idempotent.
    fn fail_and_purge(&self, query: FragmentInstanceId, error: &str) {
        self.purge(query, error, true);
    }

    /// Ends `query` here after the FE ended it normally, without failing it anywhere. Its later
    /// fragments are refused like a failed query's, with `reason`.
    fn release_query(&self, query: FragmentInstanceId, reason: &str) {
        self.purge(query, reason, false);
    }

    fn purge(&self, query: FragmentInstanceId, error: &str, failed: bool) {
        self.deadlines.end(query);
        self.results.fail_query(query, error);
        self.forget_descriptor_table(query);
        // The first cause is kept.
        self.ends.fail(query, error);
        if failed {
            self.executor.refuse_query(query);
            info!(%query, error, "failed a query on this CN");
        } else {
            info!(%query, reason = error, "ended a finished query on this CN");
        }
        if self.exchange.is_some() {
            // Stops the query's fragments that still run in the engine, whatever they wait for.
            self.executor
                .cancel_query(exchange_query_number(query), error, !failed);
        }
        self.end_exchange_query(query, failed.then_some(error));
    }

    /// Starts the deadline of `params`' query from its first fragment here, when the FE sent a
    /// query timeout, and widens how long ended queries are remembered to match it.
    fn start_deadline(&self, params: &TExecPlanFragmentParams) {
        let (Some(query), Some(timeout)) = (
            Self::query_id(params),
            deadlines::query_timeout(
                params
                    .query_options
                    .as_ref()
                    .and_then(|options| options.query_timeout),
            ),
        ) else {
            return;
        };
        if let Some(window) = self.ends.observe_timeout(timeout) {
            self.results.set_window(window);
            self.descriptor_tables
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .set_window(window);
        }
        if self.deadlines.start(query, timeout) {
            let service = self.clone();
            let spawned = std::thread::Builder::new()
                .name("query-deadlines".to_string())
                .spawn(move || service.watch_deadlines());
            if let Err(err) = spawned {
                warn!(error = %err, "cannot watch query deadlines");
                self.deadlines.watcher_stopped();
            }
        }
    }

    /// Fails each query whose deadline passed, until no deadline is left to watch. A panic
    /// failing one query is contained, so the others' deadlines still fire; should the watcher
    /// die anyway, the next query's first fragment starts another.
    fn watch_deadlines(&self) {
        struct Stopped<'a>(&'a Deadlines);
        impl Drop for Stopped<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.watcher_stopped();
                }
            }
        }
        let _stopped = Stopped(&self.deadlines);
        loop {
            std::thread::sleep(DEADLINE_TICK);
            let (passed, left) = self.deadlines.take_passed(std::time::Instant::now());
            for deadline in passed {
                let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.deadline_passed(deadline)
                }));
                if let Err(panic) = failed {
                    warn!(
                        query = %deadline.query,
                        panic = panic_message(panic.as_ref()),
                        "failing a query at its deadline panicked"
                    );
                }
            }
            if !left {
                return;
            }
        }
    }

    /// `deadline`'s query ran out of time here. One that already ended (the FE's own timeout
    /// came first, say) or has nothing running here any more is left alone; any other is failed
    /// with the timeout as its cause, so its result slots fail and its fragments on the exchange
    /// stop waiting.
    fn deadline_passed(&self, deadline: Deadline) {
        let query = deadline.query;
        let on_exchange = |exchange: &Arc<ExchangeMode>| exchange.queries.running(query);
        let holds =
            self.results.waits_for(query) || self.exchange.as_ref().is_some_and(on_exchange);
        if self.ends.cause(query).is_some() || self.ends.ended_by_fe(query) || !holds {
            // Nothing of it is left to run here, and after a successful query no cancel says so.
            self.end_exchange_query(query, None);
            return;
        }
        let cause = format!(
            "query timed out after {} s on this CN",
            deadline.timeout.as_secs()
        );
        // Claimed atomically: an FE cancel or a normal end since the checks above wins, and the
        // query is then not failed after the fact.
        if !self.ends.fail_unless_ended(query, &cause) {
            return;
        }
        warn!(%query, cause, "a query's deadline passed; failing it");
        self.fail_and_purge(query, &cause);
    }

    /// The sender count of every `EXCHANGE_NODE` in the fragment; empty for a leaf fragment.
    fn receiver_exchanges(
        params: &TExecPlanFragmentParams,
    ) -> std::result::Result<Vec<(i32, usize)>, String> {
        let exchange_nodes = params
            .fragment
            .as_ref()
            .and_then(|fragment| fragment.plan.as_ref())
            .map(|plan| {
                plan.nodes
                    .iter()
                    .filter(|node| node.node_type == TPlanNodeType::EXCHANGE_NODE)
                    .map(|node| node.node_id)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        exchange_nodes
            .into_iter()
            .map(|node_id| {
                let expected = params
                    .params
                    .as_ref()
                    .and_then(|exec| exec.per_exch_num_senders.get(&node_id))
                    .copied()
                    .ok_or_else(|| {
                        format!("EXCHANGE_NODE {node_id} is missing per_exch_num_senders")
                    })?;
                let expected = usize::try_from(expected).map_err(|_| {
                    format!("EXCHANGE_NODE {node_id} has negative sender count {expected}")
                })?;
                Ok((node_id, expected))
            })
            .collect()
    }

    /// Deserializes a FE batch attachment and merges common params into each instance.
    fn translate_batch_attachment(
        &self,
        protocol: Option<&str>,
        attachment: &[u8],
    ) -> std::result::Result<(), StatusPb> {
        Self::ensure_binary_protocol(protocol).map_err(Self::internal_error)?;
        let batch = Self::deserialize_binary::<TExecBatchPlanFragmentsParams>(attachment).map_err(
            |err| {
                Self::internal_error(format!(
                    "failed to deserialize TExecBatchPlanFragmentsParams: {err}"
                ))
            },
        )?;
        let common = batch.common_param.as_ref().ok_or_else(|| {
            Self::internal_error("TExecBatchPlanFragmentsParams.common_param is missing")
        })?;
        let instances = batch.unique_param_per_instance.as_ref().ok_or_else(|| {
            Self::internal_error(
                "TExecBatchPlanFragmentsParams.unique_param_per_instance is missing",
            )
        })?;

        if instances.is_empty() {
            return Err(Self::internal_error(
                "TExecBatchPlanFragmentsParams.unique_param_per_instance is empty",
            ));
        }

        // The FE puts the query's descriptor table in common_param and gives each instance an
        // empty one marked cached. Like the BE, which prepares common_param before any instance,
        // cache the shared table for the query first.
        self.resolve_descriptor_table(common)
            .map_err(Self::internal_error)?;

        for (idx, instance) in instances.iter().enumerate() {
            let mut params = instance.clone();
            if params
                .desc_tbl
                .as_ref()
                .is_none_or(Self::is_cached_reference)
            {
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

            self.process_fragment(&params)
                .map_err(|err| self.dispatch_error(&params, format!("fragment {idx}: {err}")))?;
        }

        Ok(())
    }

    /// Converts a StarRocks thrift plan fragment to Substrait, with each exchange in `inputs` read
    /// as a stream, logs its protobuf debug output, and returns the translated plan for execution.
    #[instrument(skip_all)]
    fn translate_fragment_logged(
        &self,
        params: &TExecPlanFragmentParams,
        inputs: &[ExchangeInput],
        dump_seq: Option<u64>,
    ) -> std::result::Result<TranslatedPlan, String> {
        let translated = self
            .translator
            .translate_fragment_with_exchange_inputs(params, inputs)
            .map_err(|err| err.to_string())?;
        info!(
            output_names = ?translated.output_names,
            plan = ?translated.plan,
            "translated StarRocks plan fragment"
        );
        self.dump_substrait(&translated, dump_seq);
        Ok(translated)
    }

    /// Writes the translated Substrait plan bytes to `$SIRIUS_CN_DUMP_FRAGMENTS/plan-<seq>.substrait`
    /// so a failing plan can be replayed against the engine in isolation. No-op when unset.
    fn dump_substrait(&self, translated: &TranslatedPlan, dump_seq: Option<u64>) {
        let (Some(dir), Some(seq)) = (&self.dump_dir, dump_seq) else {
            return;
        };
        let path = dir.join(format!("plan-{seq:04}.substrait"));
        if let Err(err) = std::fs::write(&path, translated.to_substrait_bytes()) {
            warn!(error = %err, path = %path.display(), "failed to dump substrait plan");
        }
    }

    /// Classifies the fragment output sink: `Ok(true)` for a MySQL text-protocol RESULT_SINK this
    /// CN can encode, `Ok(false)` for a non-result sink, and `Err` for a RESULT_SINK whose format
    /// is not supported yet (binary rows, HTTP/FILE/Arrow Flight, etc.).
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

    /// The query a fragment belongs to.
    fn query_id(params: &TExecPlanFragmentParams) -> Option<FragmentInstanceId> {
        params
            .params
            .as_ref()
            .map(|exec| FragmentInstanceId::from(&exec.query_id))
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

    /// StarRocks OK status.
    fn ok_status() -> StatusPb {
        StatusPb {
            status_code: TStatusCode::OK.0,
            error_msgs: Vec::new(),
        }
    }

    /// StarRocks CANCELLED status: the query already failed, for the reason in `message`.
    fn cancelled(message: impl Into<String>) -> StatusPb {
        StatusPb {
            status_code: TStatusCode::CANCELLED.0,
            error_msgs: vec![message.into()],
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

/// What a panic said, when it said it with a string.
fn panic_message(panic: &(dyn std::any::Any + Send)) -> &str {
    panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no message")
}

/// Takes the fragment out of `pending`, once.
fn take_pending<T>(pending: &Mutex<Option<T>>) -> Option<T> {
    pending.lock().ok().and_then(|mut ready| ready.take())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::mpsc::channel;

    use prost::Message;
    use starrocks_thrift::{
        data::TResultBatch,
        data_sinks::{TDataSink, TResultSink},
        descriptors::{TDescriptorTable, TSlotDescriptor, TTableDescriptor, TTupleDescriptor},
        internal_service::{InternalServiceVersion, TPlanFragmentExecParams},
        partitions::TDataPartition,
        plan_nodes::{TFileScanNode, TPlan, TPlanNode},
        planner::TPlanFragment,
        types::{
            TPrimitiveType, TScalarType, TTableType, TTypeDesc, TTypeNode, TTypeNodeType, TUniqueId,
        },
    };
    use thrift::{protocol::TBinaryOutputProtocol, transport::TIoChannel};
    use tower::{Service, ServiceExt};

    use super::*;
    use crate::{
        ComputeNodeConfig,
        fragment_executor::FragmentResult,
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
        // This mirrors FE batch dispatch (`Deployer.execRemoteBatchFragmentsAsync`): the query's
        // descriptor table is in common_param, and each instance carries its scan plan and an
        // empty descriptor table marked cached.
        let query_id = TUniqueId::new(9, 1);
        let mut desc = tpch_desc_table();
        desc.is_cached = Some(false);
        let mut common = fragment_params(None, Some(desc));
        common.params = Some(exec_params(query_id.clone(), TUniqueId::new(9, 2)));
        let instance = |plan, instance_id| {
            let cached = TDescriptorTable::new(None, Vec::new(), None, Some(true));
            let mut params = fragment_params(Some(plan), Some(cached));
            // #2038: every fragment needs a place to send its results.
            params.fragment.as_mut().unwrap().output_sink = Some(result_sink());
            params.params = Some(exec_params(query_id.clone(), instance_id));
            params
        };
        let batch = TExecBatchPlanFragmentsParams::new(
            Some(common),
            Some(vec![
                instance(scan_plan(0, 0), TUniqueId::new(9, 2)),
                instance(scan_plan(1, 1), TUniqueId::new(9, 3)),
            ]),
        );
        let result = call_exec_batch_plan_fragments(
            PExecBatchPlanFragmentsRequest {
                attachment_protocol: Some("binary".to_string()),
            },
            serialize_binary(&batch),
        );

        let status = result.status.unwrap();
        assert_eq!(
            status.status_code,
            TStatusCode::OK.0,
            "{:?}",
            status.error_msgs
        );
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

    /// The FE's cancel of query `(query, 0)`.
    fn cancel_with(
        service: &SiriusComputeNodeService,
        query: i64,
        reason: Option<crate::proto::starrocks::PPlanFragmentCancelReason>,
        message: Option<&str>,
    ) -> StatusPb {
        cancel_query(service, PUniqueId { hi: query, lo: 0 }, reason, message)
    }

    /// As the FE sends it: the query id, an instance id, the reason, and for INTERNAL_ERROR the
    /// error that failed the query.
    fn cancel_query(
        service: &SiriusComputeNodeService,
        query: PUniqueId,
        reason: Option<crate::proto::starrocks::PPlanFragmentCancelReason>,
        message: Option<&str>,
    ) -> StatusPb {
        let request = PCancelPlanFragmentRequest {
            finst_id: PUniqueId {
                hi: query.hi,
                lo: query.lo + 1,
            },
            cancel_reason: reason.map(|reason| reason as i32),
            is_pipeline: Some(true),
            query_id: Some(query),
            error_message: message.map(str::to_string),
        };
        let response = route(
            service,
            methods::CANCEL_PLAN_FRAGMENT,
            request.encode_to_vec(),
            Vec::new(),
        );
        PCancelPlanFragmentResult::decode(response.body.as_slice())
            .unwrap()
            .status
    }

    fn fetch_error(service: &SiriusComputeNodeService, query: i64, instance: i64) -> String {
        let fetched = route(
            service,
            methods::FETCH_DATA,
            fetch_request(query, instance),
            Vec::new(),
        );
        let fetched = PFetchDataResult::decode(fetched.body.as_slice()).unwrap();
        assert_eq!(fetched.status.status_code, TStatusCode::INTERNAL_ERROR.0);
        fetched.status.error_msgs.join("; ")
    }

    /// Waits for the fragments `service` runs off their dispatch calls to finish.
    fn fragments_done(service: &SiriusComputeNodeService) {
        eventually("the dispatched fragments to finish", || {
            service.fragments_running.load(Ordering::SeqCst) == 0
        });
    }

    /// Waits for `done`, which another thread makes true.
    fn eventually(what: &str, done: impl Fn() -> bool) {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while !done() {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for {what}"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Dispatches `params` alone in a batch, as the FE's batch dispatch does.
    fn exec_batch(
        service: &SiriusComputeNodeService,
        params: &TExecPlanFragmentParams,
    ) -> StatusPb {
        let batch = TExecBatchPlanFragmentsParams::new(
            Some(fragment_params(None, Some(desc_table()))),
            Some(vec![params.clone()]),
        );
        let response = route(
            service,
            methods::EXEC_BATCH_PLAN_FRAGMENTS,
            PExecBatchPlanFragmentsRequest {
                attachment_protocol: Some("binary".to_string()),
            }
            .encode_to_vec(),
            serialize_binary(&batch),
        );
        PExecBatchPlanFragmentsResult::decode(response.body.as_slice())
            .unwrap()
            .status
            .unwrap()
    }

    fn with_timeout(mut params: TExecPlanFragmentParams, seconds: i32) -> TExecPlanFragmentParams {
        params.query_options = Some(starrocks_thrift::internal_service::TQueryOptions {
            query_timeout: Some(seconds),
            ..Default::default()
        });
        params
    }

    #[test]
    fn sink_mode_follows_destinations_and_partition_type() {
        let keys = vec![1];
        let mode = |partition, destinations| {
            SiriusComputeNodeService::sink_mode(partition, destinations, Some(&keys))
        };
        assert_eq!(
            mode(TPartitionType::HASH_PARTITIONED, 1),
            Ok((false, Vec::new())),
            "one destination is a gather"
        );
        assert_eq!(
            mode(TPartitionType::UNPARTITIONED, 2),
            Ok((true, Vec::new()))
        );
        assert_eq!(
            mode(TPartitionType::HASH_PARTITIONED, 2),
            Ok((false, vec![1]))
        );
        let err = mode(TPartitionType::RANDOM, 2).unwrap_err();
        assert!(err.contains("does not support"), "{err}");
        let err = SiriusComputeNodeService::sink_mode(TPartitionType::HASH_PARTITIONED, 2, None)
            .unwrap_err();
        assert!(err.contains("without partition key columns"), "{err}");
    }

    /// Fragment instance `instance` of query `query`: one plan node feeding `sink`.
    fn query_fragment(
        query: i64,
        instance: i64,
        node: TPlanNode,
        sink: TDataSink,
    ) -> TExecPlanFragmentParams {
        let mut params = fragment_params(Some(TPlan::new(vec![node])), Some(desc_table()));
        params.fragment.as_mut().unwrap().output_sink = Some(sink);
        params.params = Some(exec_params(
            TUniqueId::new(query, 0),
            TUniqueId::new(query, instance),
        ));
        params
    }

    /// Dispatches `params`, then waits for the fragment it started to finish running, so the
    /// caller sees what the run did.
    fn exec(service: &SiriusComputeNodeService, params: &TExecPlanFragmentParams) -> StatusPb {
        let status = dispatch(service, params);
        fragments_done(service);
        status
    }

    /// The `exec_plan_fragment` reply to `params`, without waiting for a fragment it started.
    fn dispatch(service: &SiriusComputeNodeService, params: &TExecPlanFragmentParams) -> StatusPb {
        let response = route(
            service,
            methods::EXEC_PLAN_FRAGMENT,
            PExecPlanFragmentRequest {
                attachment_protocol: Some("binary".to_string()),
            }
            .encode_to_vec(),
            serialize_binary(params),
        );
        PExecPlanFragmentResult::decode(response.body.as_slice())
            .unwrap()
            .status
    }

    fn exec_ok(service: &SiriusComputeNodeService, params: &TExecPlanFragmentParams) {
        let status = exec(service, params);
        assert_eq!(
            status.status_code,
            TStatusCode::OK.0,
            "{:?}",
            status.error_msgs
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
        // Minimal single-node result fragment with a descriptor table for direct translation.
        let mut params = fragment_params(Some(scan_plan(0, 0)), Some(desc_table()));
        params.fragment.as_mut().unwrap().output_sink = Some(result_sink());
        params.params = Some(exec_params(TUniqueId::new(0, 1), TUniqueId::new(0, 2)));
        params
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

    /// Runs fragments like the stub, recording what each run was handed and the queries the
    /// service ended and aborted on the exchange.
    #[derive(Debug, Default)]
    struct ExchangeRecorder {
        runs: Mutex<Vec<ExchangeRun>>,
        /// The query groups stopped: number, reason, and whether the query ended normally.
        cancelled: Mutex<Vec<(u64, String, bool)>>,
        aborted: Mutex<Vec<(u64, String)>>,
        ended: Mutex<Vec<u64>>,
        /// Holds a fragment that reads an exchange until the test lets go, as rows that have
        /// not arrived would.
        rows: Option<Mutex<std::sync::mpsc::Receiver<()>>>,
        /// Panics when asked to refuse this query, as a bug failing one query would.
        panics_refusing: Option<FragmentInstanceId>,
    }

    #[derive(Clone, Debug)]
    struct ExchangeRun {
        edges: Option<ExchangeEdges>,
        group: Option<QueryGroup>,
        /// The columns of each stream the plan reads, by exchange node id.
        streams: Vec<(i32, Vec<String>)>,
    }

    impl FragmentExecutor for ExchangeRecorder {
        fn execute(&self, translated: &TranslatedPlan) -> Result<FragmentResult, String> {
            StubExecutor.execute(translated)
        }

        fn run_fragment(&self, run: FragmentRun<'_>) -> Result<Option<FragmentResult>, String> {
            self.runs.lock().unwrap().push(ExchangeRun {
                edges: run.exchange.clone(),
                group: run.group,
                streams: run
                    .plan
                    .stream_inputs
                    .iter()
                    .map(|stream| {
                        let names = stream.columns.iter().map(|column| column.name.clone());
                        (stream.node_id, names.collect())
                    })
                    .collect(),
            });
            let reads = |edges: &ExchangeEdges| !edges.inputs.is_empty();
            if let Some(rows) = self
                .rows
                .as_ref()
                .filter(|_| run.exchange.as_ref().is_some_and(reads))
            {
                rows.lock()
                    .unwrap()
                    .recv()
                    .map_err(|_| "the exchange query was aborted".to_string())?;
            }
            StubExecutor.run_fragment(run)
        }

        fn refuse_query(&self, query: FragmentInstanceId) {
            if self.panics_refusing == Some(query) {
                panic!("refusing query {query} failed");
            }
        }

        fn cancel_query(&self, query: u64, reason: &str, normal_end: bool) {
            self.cancelled
                .lock()
                .unwrap()
                .push((query, reason.to_string(), normal_end));
        }

        fn abort_exchange_query(&self, query: u64, reason: &str) {
            self.aborted
                .lock()
                .unwrap()
                .push((query, reason.to_string()));
        }

        fn end_exchange_query(&self, query: u64) {
            self.ended.lock().unwrap().push(query);
        }
    }

    /// The brpc addresses of the four CNs the weather-4cn fragments were recorded on, cn0 to
    /// cn3: their workers in exchange mode.
    const WEATHER_CNS: [&str; 4] = [
        "127.0.0.1:8060",
        "127.0.0.1:8160",
        "127.0.0.1:8260",
        "127.0.0.1:8360",
    ];

    /// The weather-4cn query's id, and its number on the exchange: the low 44 bits of the id's
    /// halves xored, xor the high 20.
    const WEATHER_QUERY_HI: i64 = 0x01a2_33c9_b718_7221;
    const WEATHER_QUERY_LO: i64 = 0x87e0_a4f6_4225_fd69_u64 as i64;
    const WEATHER_QUERY: u64 = 0x73f_f535_eb61;
    const WEATHER_QUERY_ID: PUniqueId = PUniqueId {
        hi: WEATHER_QUERY_HI,
        lo: WEATHER_QUERY_LO,
    };

    /// cn1 of the weather-4cn cluster in exchange mode, among the CNs at `brpc_peers`, running
    /// fragments on `executor`.
    fn weather_cn1(
        brpc_peers: &[&str],
        executor: ExchangeRecorder,
    ) -> (SiriusComputeNodeService, Arc<ExchangeRecorder>) {
        let node = ComputeNodeConfig {
            brpc_port: 8160,
            ..ComputeNodeConfig::default()
        };
        let brpc_peers: Vec<String> = brpc_peers.iter().map(|peer| peer.to_string()).collect();
        let exchange_peers: Vec<String> = (0..brpc_peers.len())
            .map(|worker| format!("127.0.0.1:{}", 7000 + worker))
            .collect();
        let world = ExchangeWorld::from_flags(&exchange_peers, &brpc_peers, &node).unwrap();
        assert!(world.is_some());
        let executor = Arc::new(executor);
        let service = SiriusComputeNodeService::with_executor(executor.clone()).on_exchange(world);
        (service, executor)
    }

    /// The recorded weather-4cn instance `name` (the fixture's README says which CN got it).
    fn weather(name: &str) -> TExecPlanFragmentParams {
        let path = format!(
            "{}/crates/starrocks-plan-translator/tests/fixtures/weather-4cn/{name}.bin",
            env!("CARGO_MANIFEST_DIR")
        );
        let bytes = std::fs::read(&path).unwrap_or_else(|err| panic!("{path}: {err}"));
        SiriusComputeNodeService::deserialize_binary::<TExecPlanFragmentParams>(&bytes)
            .unwrap_or_else(|err| panic!("{path}: {err}"))
    }

    fn weather_edges(inputs: &[(i32, u32)], output: Option<ExchangeOutput>) -> ExchangeEdges {
        ExchangeEdges {
            query: WEATHER_QUERY,
            inputs: inputs.to_vec(),
            output,
        }
    }

    fn positional(node_id: i32) -> Vec<(i32, Vec<String>)> {
        vec![(node_id, vec!["c0".to_string(), "c1".to_string()])]
    }

    #[test]
    fn the_fragments_of_one_cn_run_on_the_engines_exchange() {
        let (service, executor) = weather_cn1(&WEATHER_CNS, ExchangeRecorder::default());
        // What the FE sent cn1, receivers first: none waits for its senders.
        for name in ["gather", "merge-1", "leaf-1"] {
            exec_ok(&service, &weather(name));
        }
        let runs = executor.runs.lock().unwrap().clone();
        let [gather, merge, leaf] = runs.as_slice() else {
            panic!("three fragments ran: {runs:?}");
        };

        // The leaf hashes on the group key, column 0, to the merge instances in the FE's order:
        // merge-0 on cn2, then merge-1 on cn1.
        assert_eq!(
            leaf.edges,
            Some(weather_edges(
                &[],
                Some(ExchangeOutput {
                    node_id: 2,
                    routing: ExchangeRouting::Hash(vec![0]),
                    target_workers: vec![2, 1],
                })
            ))
        );
        assert!(leaf.streams.is_empty());
        // The merge reads the four leaves and gathers on cn1.
        assert_eq!(
            merge.edges,
            Some(weather_edges(
                &[(2, 4)],
                Some(ExchangeOutput {
                    node_id: 4,
                    routing: ExchangeRouting::Gather,
                    target_workers: vec![1],
                })
            ))
        );
        assert_eq!(merge.streams, positional(2));
        assert_eq!(gather.edges, Some(weather_edges(&[(4, 2)], None)));
        assert_eq!(gather.streams, positional(4));
        // The three are one query group in the engine: the FE's count of the query's fragments on
        // this CN, and its query timeout.
        let group = gather
            .group
            .expect("a fragment on the exchange has a group");
        assert_eq!(group.expected_members, 3);
        assert_eq!(merge.group, Some(group));
        assert_eq!(leaf.group, Some(group));

        assert!(
            executor.ended.lock().unwrap().is_empty(),
            "its fragments finishing does not end a query: another may still come"
        );

        // The gather's rows reach the FE, and its last row ends the query on the exchange.
        let fetch = || {
            route(
                &service,
                methods::FETCH_DATA,
                fetch_request(WEATHER_QUERY_HI, WEATHER_QUERY_LO + 1),
                Vec::new(),
            )
        };
        let rows = fetch();
        let reply = PFetchDataResult::decode(rows.body.as_slice()).unwrap();
        assert_eq!(reply.status.status_code, TStatusCode::OK.0);
        assert_eq!(reply.eos, Some(false));
        let batch =
            SiriusComputeNodeService::deserialize_binary::<TResultBatch>(&rows.attachment).unwrap();
        assert_eq!(batch.rows.len(), 1);
        let reply = PFetchDataResult::decode(fetch().body.as_slice()).unwrap();
        assert_eq!(reply.eos, Some(true));
        assert_eq!(*executor.ended.lock().unwrap(), [WEATHER_QUERY]);
        // The FE's cancel of the finished query finds it ended.
        cancel_query(
            &service,
            WEATHER_QUERY_ID,
            Some(crate::proto::starrocks::PPlanFragmentCancelReason::QueryFinished),
            None,
        );
        fragments_done(&service);
        assert_eq!(*executor.ended.lock().unwrap(), [WEATHER_QUERY]);
        assert!(executor.aborted.lock().unwrap().is_empty());
    }

    #[test]
    fn a_fragment_on_the_exchange_without_the_fes_instance_count_is_refused() {
        let (service, executor) = weather_cn1(&WEATHER_CNS, ExchangeRecorder::default());
        let mut leaf = weather("leaf-1");
        leaf.params.as_mut().unwrap().instances_number = None;
        let status = exec(&service, &leaf);
        assert_eq!(status.status_code, TStatusCode::INTERNAL_ERROR.0);
        let message = status.error_msgs.join(" ");
        assert!(message.contains("instances_number"), "{message}");
        assert!(executor.runs.lock().unwrap().is_empty());
    }

    #[test]
    fn a_destination_outside_the_exchange_world_fails_the_fragment() {
        // cn2, where merge-0 runs, is not among the peers.
        let (service, executor) = weather_cn1(
            &[WEATHER_CNS[0], WEATHER_CNS[1], WEATHER_CNS[3]],
            ExchangeRecorder::default(),
        );
        let status = exec(&service, &weather("leaf-1"));
        assert_eq!(status.status_code, TStatusCode::INTERNAL_ERROR.0);
        let error = status.error_msgs.join("; ");
        assert!(
            error.contains("destination 127.0.0.1:8260") && error.contains("not in --brpc-peers"),
            "{error}"
        );
        assert_eq!(executor.runs.lock().unwrap().len(), 0);
        assert!(
            executor.ended.lock().unwrap().is_empty(),
            "nothing reached the exchange"
        );
    }

    #[test]
    fn a_second_instance_of_a_fragment_on_one_cn_is_refused() {
        let (service, executor) = weather_cn1(&WEATHER_CNS, ExchangeRecorder::default());
        exec_ok(&service, &weather("leaf-1"));
        // Another instance of the leaf fragment, which the FE sent to cn3.
        let status = exec(&service, &weather("leaf-0"));
        assert_eq!(status.status_code, TStatusCode::INTERNAL_ERROR.0);
        let error = status.error_msgs.join("; ");
        assert!(
            error.contains("already runs an instance of the fragment that sends to exchange 2"),
            "{error}"
        );
        assert_eq!(executor.runs.lock().unwrap().len(), 1);
        // The query failed here, so it fails on every worker and ends here.
        let aborted = executor.aborted.lock().unwrap().clone();
        assert_eq!(aborted.len(), 1, "{aborted:?}");
        assert_eq!(aborted[0].0, WEATHER_QUERY);
        assert!(
            aborted[0].1.contains("already runs an instance"),
            "{aborted:?}"
        );
        assert_eq!(*executor.ended.lock().unwrap(), [WEATHER_QUERY]);
    }

    #[test]
    fn a_sender_only_cn_ends_a_query_on_the_exchange_at_its_deadline() {
        // After a successful query the FE sends such a CN no cancel.
        let (service, executor) = weather_cn1(&WEATHER_CNS, ExchangeRecorder::default());
        exec_ok(&service, &with_timeout(weather("leaf-1"), 1));
        assert!(executor.ended.lock().unwrap().is_empty());
        eventually("the query's deadline to end it on the exchange", || {
            *executor.ended.lock().unwrap() == [WEATHER_QUERY]
        });
        assert!(executor.aborted.lock().unwrap().is_empty());
    }

    #[test]
    fn the_fes_cancel_ends_a_query_on_the_exchange_and_a_failure_aborts_it_first() {
        use crate::proto::starrocks::PPlanFragmentCancelReason as Reason;
        let ended_after = |reason, message| {
            let (service, executor) = weather_cn1(&WEATHER_CNS, ExchangeRecorder::default());
            exec_ok(&service, &weather("leaf-1"));
            cancel_query(&service, WEATHER_QUERY_ID, Some(reason), message);
            eventually("the cancel to end the query on the exchange", || {
                *executor.ended.lock().unwrap() == [WEATHER_QUERY]
            });
            executor.aborted.lock().unwrap().clone()
        };
        assert!(ended_after(Reason::QueryFinished, None).is_empty());
        assert_eq!(
            ended_after(Reason::InternalError, Some("a scan failed on cn3")),
            [(
                WEATHER_QUERY,
                "query cancelled: a scan failed on cn3".to_string()
            )]
        );
    }

    #[test]
    fn a_cancel_stops_the_querys_group_in_the_engine() {
        use crate::proto::starrocks::PPlanFragmentCancelReason as Reason;
        let cancelled_after = |reason, message| {
            let (service, executor) = weather_cn1(&WEATHER_CNS, ExchangeRecorder::default());
            exec_ok(&service, &weather("leaf-1"));
            cancel_query(&service, WEATHER_QUERY_ID, Some(reason), message);
            eventually("the cancel to reach the engine's query group", || {
                !executor.cancelled.lock().unwrap().is_empty()
            });
            executor.cancelled.lock().unwrap().clone()
        };
        // A normal end cancels what still runs without failing it.
        let finished = cancelled_after(Reason::QueryFinished, None);
        assert!(
            matches!(finished.as_slice(), [(WEATHER_QUERY, _, true)]),
            "{finished:?}"
        );
        let failed = cancelled_after(Reason::InternalError, Some("a scan failed on cn3"));
        assert!(
            matches!(failed.as_slice(), [(WEATHER_QUERY, reason, false)]
                if reason.contains("a scan failed on cn3")),
            "{failed:?}"
        );
    }

    #[test]
    fn a_receiver_whose_rows_never_come_is_failed_and_aborted_at_its_deadline() {
        let (lost_sender, rows) = channel();
        let (service, executor) = weather_cn1(
            &WEATHER_CNS,
            ExchangeRecorder {
                rows: Some(Mutex::new(rows)),
                ..ExchangeRecorder::default()
            },
        );
        // The dispatch replies while the gather waits on the exchange.
        let gather = with_timeout(weather("gather"), 1);
        assert_eq!(dispatch(&service, &gather).status_code, TStatusCode::OK.0);
        let timed_out = "query timed out after 1 s on this CN";
        assert_eq!(
            fetch_error(&service, WEATHER_QUERY_HI, WEATHER_QUERY_LO + 1),
            timed_out
        );
        eventually("the deadline to abort the query on the exchange", || {
            *executor.aborted.lock().unwrap() == [(WEATHER_QUERY, timed_out.to_string())]
        });
        assert!(
            executor.ended.lock().unwrap().is_empty(),
            "the gather still runs"
        );
        // The abort is what ends the run, and the run's end is what ends the query, once.
        drop(lost_sender);
        fragments_done(&service);
        assert_eq!(*executor.ended.lock().unwrap(), [WEATHER_QUERY]);
        assert_eq!(executor.aborted.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_query_over_here_ends_on_the_exchange_when_its_last_fragment_finished() {
        let query = FragmentInstanceId::from_halves(WEATHER_QUERY_HI, WEATHER_QUERY_LO);
        let scan_exploded = [(WEATHER_QUERY, "scan exploded".to_string())];

        // The merge, a sender, still waits for its rows when the query fails.
        let (service, executor, lost_sender) = weather_cn1_without_rows();
        let merge = weather("merge-1");
        assert_eq!(dispatch(&service, &merge).status_code, TStatusCode::OK.0);
        service.fail_and_purge(query, "scan exploded");
        assert_eq!(*executor.aborted.lock().unwrap(), scan_exploded);
        assert!(
            executor.ended.lock().unwrap().is_empty(),
            "an end now would erase the abort before the merge saw it"
        );
        service.fail_and_purge(query, "another error");
        drop(lost_sender);
        fragments_done(&service);
        assert_eq!(*executor.ended.lock().unwrap(), [WEATHER_QUERY]);
        assert_eq!(*executor.aborted.lock().unwrap(), scan_exploded);

        // Nothing of the query runs here: the end follows the abort at once.
        let (service, executor) = weather_cn1(&WEATHER_CNS, ExchangeRecorder::default());
        exec_ok(&service, &weather("leaf-1"));
        service.fail_and_purge(query, "scan exploded");
        assert_eq!(*executor.aborted.lock().unwrap(), scan_exploded);
        assert_eq!(*executor.ended.lock().unwrap(), [WEATHER_QUERY]);

        // A normal end waits for the last fragment too, and aborts nothing.
        let (service, executor, lost_sender) = weather_cn1_without_rows();
        assert_eq!(dispatch(&service, &merge).status_code, TStatusCode::OK.0);
        service.release_query(query, ENDED_NORMALLY);
        assert!(executor.ended.lock().unwrap().is_empty());
        lost_sender.send(()).unwrap();
        fragments_done(&service);
        assert_eq!(*executor.ended.lock().unwrap(), [WEATHER_QUERY]);
        assert!(executor.aborted.lock().unwrap().is_empty());
    }

    #[test]
    fn two_queries_with_the_same_hi_do_not_disturb_each_other() {
        // The FE's ids are UUIDv7: two queries of one millisecond share `hi` once in 4,096.
        use crate::proto::starrocks::PPlanFragmentCancelReason as Reason;
        let id = |lo| FragmentInstanceId::from_halves(80, lo);
        let (first, second) = (id(100), id(200));
        assert_ne!(exchange_query_number(first), exchange_query_number(second));

        // Result instance `lo + 1` of query `(80, lo)`.
        let fragment = |lo: i64, desc: TDescriptorTable| {
            let mut params = fragment_params(Some(scan_plan(0, 0)), Some(desc));
            params.fragment.as_mut().unwrap().output_sink = Some(result_sink());
            params.params = Some(exec_params(
                TUniqueId::new(80, lo),
                TUniqueId::new(80, lo + 1),
            ));
            with_timeout(params, 60)
        };
        let service = SiriusComputeNodeService::new();
        let cached_slots = |lo: i64| {
            let reference = TDescriptorTable::new(None, Vec::new(), None, Some(true));
            let resolved = service.resolve_descriptor_table(&fragment(lo, reference));
            resolved.map(|params| params.desc_tbl.unwrap().slot_descriptors.unwrap().len())
        };
        exec_ok(&service, &fragment(100, desc_table()));
        exec_ok(&service, &fragment(200, tpch_desc_table()));
        assert_eq!(cached_slots(100), Ok(2));
        assert_eq!(cached_slots(200), Ok(4));

        cancel_query(
            &service,
            PUniqueId { hi: 80, lo: 100 },
            Some(Reason::UserCancel),
            None,
        );
        eventually("the purge", || service.deadlines.remaining(first).is_none());
        let cancelled = "query cancelled: the user cancelled the query";
        assert_eq!(fetch_error(&service, 80, 101), cancelled);
        assert!(cached_slots(100).is_err());
        assert_eq!(service.ends.cause(second), None);
        assert!(!service.ends.ended_by_fe(second));
        assert!(service.deadlines.remaining(second).is_some());
        assert_eq!(cached_slots(200), Ok(4));
        let fetch = || {
            let reply = route(
                &service,
                methods::FETCH_DATA,
                fetch_request(80, 201),
                Vec::new(),
            );
            let result = PFetchDataResult::decode(reply.body.as_slice()).unwrap();
            assert_eq!(result.status.status_code, TStatusCode::OK.0, "{result:?}");
            result.eos
        };
        assert_eq!(fetch(), Some(false));
        assert_eq!(fetch(), Some(true));
        assert!(service.ends.ended_by_fe(second));
        assert_eq!(service.deadlines.remaining(second), None);
        assert_eq!(service.ends.cause(first).as_deref(), Some(cancelled));
        assert_eq!(service.ends.cancels(first), 1);
        assert_eq!(service.ends.cancels(second), 0);

        // On the exchange.
        let (service, executor) = weather_cn1(&WEATHER_CNS, ExchangeRecorder::default());
        let leaf = weather("leaf-1");
        let mut twin = leaf.clone();
        let exec_params = twin.params.as_mut().unwrap();
        exec_params.query_id.lo += 0x1000;
        exec_params.fragment_instance_id.lo += 0x1000;
        exec_ok(&service, &leaf);
        exec_ok(&service, &twin);
        let numbers: Vec<u64> = (executor.runs.lock().unwrap().iter())
            .map(|run| run.edges.as_ref().unwrap().query)
            .collect();
        assert_eq!(numbers.len(), 2);
        assert_eq!(numbers[0], WEATHER_QUERY);
        assert_ne!(numbers[1], WEATHER_QUERY);
        service.fail_and_purge(
            FragmentInstanceId::from_halves(WEATHER_QUERY_HI, WEATHER_QUERY_LO),
            "scan exploded",
        );
        assert_eq!(*executor.ended.lock().unwrap(), [WEATHER_QUERY]);
    }

    #[test]
    fn a_fragment_without_exchange_edges_runs_off_the_exchange_in_exchange_mode() {
        let (service, executor) = weather_cn1(&WEATHER_CNS, ExchangeRecorder::default());
        let mut params = supported_fragment();
        params.fragment.as_mut().unwrap().output_sink = Some(result_sink());
        params.params = Some(exec_params(TUniqueId::new(0, 1), TUniqueId::new(0, 7)));
        exec_ok(&service, &params);
        let runs = executor.runs.lock().unwrap().clone();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].edges, None);
        let rows = route(
            &service,
            methods::FETCH_DATA,
            fetch_request(0, 7),
            Vec::new(),
        );
        assert_eq!(
            PFetchDataResult::decode(rows.body.as_slice()).unwrap().eos,
            Some(false)
        );
        assert!(!rows.attachment.is_empty());
        let end = route(
            &service,
            methods::FETCH_DATA,
            fetch_request(0, 7),
            Vec::new(),
        );
        assert_eq!(
            PFetchDataResult::decode(end.body.as_slice()).unwrap().eos,
            Some(true)
        );
        assert!(
            executor.ended.lock().unwrap().is_empty(),
            "it was never on the exchange"
        );
    }

    /// A single-fragment query: one scan feeding the RESULT_SINK instance 10 of `query`.
    fn result_fragment(query: i64) -> TExecPlanFragmentParams {
        query_fragment(query, 10, scan_node(0, 0), result_sink())
    }

    fn fetch_all(service: &SiriusComputeNodeService, query: i64) {
        for _ in 0..2 {
            route(
                service,
                methods::FETCH_DATA,
                fetch_request(query, 10),
                Vec::new(),
            );
        }
    }

    #[test]
    fn a_cancel_that_names_no_query_finds_it_by_a_result_slot_or_is_refused() {
        use crate::proto::starrocks::PPlanFragmentCancelReason as Reason;
        let service = SiriusComputeNodeService::new();
        exec_ok(&service, &result_fragment(77));
        let query = FragmentInstanceId::from_halves(77, 0);
        let cancel = |instance: i64| {
            let request = PCancelPlanFragmentRequest {
                finst_id: PUniqueId {
                    hi: 77,
                    lo: instance,
                },
                cancel_reason: Some(Reason::UserCancel as i32),
                is_pipeline: Some(true),
                query_id: None,
                error_message: None,
            };
            let response = route(
                &service,
                methods::CANCEL_PLAN_FRAGMENT,
                request.encode_to_vec(),
                Vec::new(),
            );
            let result = PCancelPlanFragmentResult::decode(response.body.as_slice()).unwrap();
            result.status.status_code
        };
        // Instance 11 has no result slot here, and its id does not say which query it is of.
        assert_eq!(cancel(11), TStatusCode::INTERNAL_ERROR.0);
        assert_eq!(service.ends.cancels(query), 0);
        assert_eq!(cancel(10), TStatusCode::OK.0);
        assert_eq!(service.ends.cancels(query), 1);
    }

    #[test]
    fn a_translate_only_cn_accepts_every_fragment_and_runs_none() {
        // Off the exchange an exchange node does not translate.
        let untranslatable = weather("gather");
        assert_eq!(
            exec(&SiriusComputeNodeService::new(), &untranslatable).status_code,
            TStatusCode::INTERNAL_ERROR.0
        );
        let executor = Arc::new(ExchangeRecorder::default());
        let mut service = SiriusComputeNodeService::with_executor(executor.clone());
        service.translate_only = true;
        exec_ok(&service, &result_fragment(75));
        exec_ok(&service, &untranslatable);
        assert!(executor.runs.lock().unwrap().is_empty());
        let error = fetch_error(&service, 75, 10);
        assert!(error.contains("no buffered result"), "{error}");

        // In exchange mode.
        let (mut service, executor) = weather_cn1(&WEATHER_CNS, ExchangeRecorder::default());
        service.translate_only = true;
        for name in ["gather", "merge-1", "leaf-1"] {
            exec_ok(&service, &weather(name));
        }
        assert!(executor.runs.lock().unwrap().is_empty());
        assert!(executor.ended.lock().unwrap().is_empty());
        let error = fetch_error(&service, WEATHER_QUERY_HI, WEATHER_QUERY_LO + 1);
        assert!(error.contains("no buffered result"), "{error}");
    }

    #[test]
    fn a_dumping_cn_writes_each_fragment_it_receives_and_its_translated_plan() {
        let dir = tempfile::tempdir().unwrap();
        let dumped = || {
            let mut names: Vec<String> = std::fs::read_dir(dir.path())
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        };
        let mut service = SiriusComputeNodeService::new();
        service.dump_dir = Some(dir.path().to_path_buf());
        let params = result_fragment(76);
        exec_ok(&service, &params);
        // The sequence number counts every fragment the process dumped.
        let [fragment, plan] = &dumped()[..] else {
            panic!("a fragment and its plan: {:?}", dumped());
        };
        let seq = (fragment.strip_prefix("fragment-"))
            .and_then(|name| name.strip_suffix(".txt"))
            .unwrap_or_else(|| panic!("{fragment}"));
        assert_eq!(seq.len(), 4, "{fragment}");
        assert_eq!(plan, &format!("plan-{seq}.substrait"));
        // The Debug text debug_to_thrift.py reads, of the fragment as it came off the wire.
        let received = serialize_binary(&params);
        let received =
            SiriusComputeNodeService::deserialize_binary::<TExecPlanFragmentParams>(&received);
        let text = std::fs::read_to_string(dir.path().join(fragment)).unwrap();
        assert!(text == format!("{:#?}", received.unwrap()), "{fragment}");
        let translated = service
            .translator
            .translate_fragment_with_exchange_inputs(&params, &[])
            .unwrap();
        assert_eq!(
            std::fs::read(dir.path().join(plan)).unwrap(),
            translated.to_substrait_bytes()
        );

        // A fragment that does not translate is dumped too, without a plan.
        service.translate_only = true;
        exec_ok(&service, &weather("gather"));
        let names = dumped();
        assert_eq!(names.len(), 3, "{names:?}");
        assert!(names[1].starts_with("fragment-"), "{names:?}");
    }

    #[test]
    fn a_cancel_before_dispatch_keeps_late_fragments_off_the_gpu() {
        use crate::proto::starrocks::PPlanFragmentCancelReason as Reason;
        let (service, executor) = weather_cn1(&WEATHER_CNS, ExchangeRecorder::default());
        assert_eq!(
            cancel_query(&service, WEATHER_QUERY_ID, Some(Reason::UserCancel), None).status_code,
            TStatusCode::OK.0
        );
        for late in ["leaf-1", "gather"] {
            let status = exec(&service, &weather(late));
            assert_eq!(status.status_code, TStatusCode::CANCELLED.0);
            assert!(
                status.error_msgs[0].starts_with("query cancelled: the user cancelled the query"),
                "{status:?}"
            );
        }
        assert!(executor.runs.lock().unwrap().is_empty(), "nothing ran");
        assert!(
            executor.ended.lock().unwrap().is_empty(),
            "nothing reached the exchange"
        );
    }

    #[test]
    fn a_cancel_after_the_query_finished_changes_nothing() {
        use crate::proto::starrocks::PPlanFragmentCancelReason as Reason;
        let service = SiriusComputeNodeService::new();
        exec_ok(&service, &result_fragment(61));
        fetch_all(&service, 61);
        // One cancel per instance the FE still thinks runs; the second is only counted.
        for _ in 0..2 {
            let status = cancel_with(&service, 61, Some(Reason::QueryFinished), None);
            assert_eq!(status.status_code, TStatusCode::OK.0);
        }
        let query = FragmentInstanceId::from_halves(61, 0);
        assert_eq!(service.ends.cancels(query), 2, "both cancels counted");
        assert_eq!(
            service.ends.cause(query).as_deref(),
            Some("the query ended normally (QUERY_FINISHED)")
        );
    }

    #[test]
    fn a_fragment_refused_after_the_fe_ended_its_query_replies_cancelled() {
        // After a normal end the FE ignores CANCELLED but would retry a query that already
        // returned its rows on any other error, so a late dispatch replies CANCELLED, single or
        // batched. A query that failed here, with no word from the FE yet, still replies with the
        // error.
        use crate::proto::starrocks::PPlanFragmentCancelReason as Reason;
        let service = SiriusComputeNodeService::new();
        for (query, reason) in [(67, Reason::QueryFinished), (68, Reason::LimitReach)] {
            assert_eq!(
                cancel_with(&service, query, Some(reason), None).status_code,
                TStatusCode::OK.0
            );
            let late = result_fragment(query);
            let status = exec(&service, &late);
            assert_eq!(status.status_code, TStatusCode::CANCELLED.0, "{status:?}");
            assert!(
                status.error_msgs[0].starts_with(ENDED_NORMALLY),
                "{status:?}"
            );
            let status = exec_batch(&service, &late);
            assert_eq!(status.status_code, TStatusCode::CANCELLED.0, "{status:?}");
        }
        assert!(
            service
                .ends
                .fail(FragmentInstanceId::from_halves(69, 0), "scan exploded")
        );
        assert_eq!(
            exec(&service, &result_fragment(69)).status_code,
            TStatusCode::INTERNAL_ERROR.0
        );
    }

    #[test]
    fn a_cancel_refuses_the_query_before_its_purge_runs() {
        // The purge waits for a blocking thread; the only one is busy. The cancel's reply must
        // already refuse a fragment of the query arriving in that gap.
        use crate::proto::starrocks::PPlanFragmentCancelReason as Reason;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        let (release, gate) = channel::<()>();
        let blocker = runtime.spawn_blocking(move || {
            let _ = gate.recv();
        });
        let service = SiriusComputeNodeService::new();
        let request = PCancelPlanFragmentRequest {
            finst_id: PUniqueId { hi: 70, lo: 1 },
            cancel_reason: Some(Reason::UserCancel as i32),
            is_pipeline: Some(true),
            query_id: Some(PUniqueId { hi: 70, lo: 0 }),
            error_message: None,
        };
        runtime
            .block_on(service.cancel_plan_fragment(request, Vec::new()))
            .unwrap();
        let refused = service.process_fragment(&result_fragment(70)).unwrap_err();
        assert!(
            refused.starts_with("query cancelled: the user cancelled the query"),
            "{refused}"
        );
        release.send(()).unwrap();
        runtime.block_on(blocker).unwrap();
    }

    #[test]
    fn a_query_that_ended_frees_its_descriptor_table() {
        use crate::proto::starrocks::PPlanFragmentCancelReason as Reason;
        let service = SiriusComputeNodeService::new();
        let cached = |query| {
            service
                .descriptor_tables
                .lock()
                .unwrap()
                .get(FragmentInstanceId::from_halves(query, 0))
                .is_some()
        };
        // Once its result sink delivered the last row.
        exec_ok(&service, &result_fragment(73));
        assert!(cached(73));
        fetch_all(&service, 73);
        assert!(!cached(73));

        // Once the FE cancels it.
        exec_ok(&service, &result_fragment(74));
        assert!(cached(74));
        cancel_with(&service, 74, Some(Reason::UserCancel), None);
        eventually("the purge", || !cached(74));
    }

    /// The weather-4cn gather as instance of `query`, with a query timeout: on a CN whose
    /// executor holds its rows back, it waits on the exchange until the query ends.
    fn waiting_gather(query: i64, timeout_s: i32) -> TExecPlanFragmentParams {
        let mut gather = with_timeout(weather("gather"), timeout_s);
        let exec = gather.params.as_mut().unwrap();
        exec.query_id.hi = query;
        exec.fragment_instance_id.hi = query;
        gather
    }

    /// cn1 with an executor that holds back the rows of every fragment that reads an exchange
    /// until the returned sender drops.
    fn weather_cn1_without_rows() -> (
        SiriusComputeNodeService,
        Arc<ExchangeRecorder>,
        std::sync::mpsc::Sender<()>,
    ) {
        let (lost_sender, rows) = channel();
        let (service, executor) = weather_cn1(
            &WEATHER_CNS,
            ExchangeRecorder {
                rows: Some(Mutex::new(rows)),
                ..ExchangeRecorder::default()
            },
        );
        (service, executor, lost_sender)
    }

    #[test]
    fn the_fes_timeout_and_the_local_deadline_end_a_query_once() {
        use crate::proto::starrocks::PPlanFragmentCancelReason as Reason;
        let query = FragmentInstanceId::from_halves(WEATHER_QUERY_HI, WEATHER_QUERY_LO);
        let dispatch_gather = |service: &SiriusComputeNodeService| {
            let gather = waiting_gather(WEATHER_QUERY_HI, 1);
            assert_eq!(dispatch(service, &gather).status_code, TStatusCode::OK.0);
        };

        // The abort ends the gather's run, which ends the query on the exchange.
        let ended_once = |service: &SiriusComputeNodeService,
                          executor: &ExchangeRecorder,
                          lost_sender: std::sync::mpsc::Sender<()>| {
            drop(lost_sender);
            fragments_done(service);
            assert_eq!(*executor.ended.lock().unwrap(), [WEATHER_QUERY]);
        };

        // The FE first: the deadline then finds the query ended and does nothing.
        let (service, executor, lost_sender) = weather_cn1_without_rows();
        dispatch_gather(&service);
        cancel_query(&service, WEATHER_QUERY_ID, Some(Reason::Timeout), None);
        std::thread::sleep(Duration::from_millis(1500));
        let cancelled = "query cancelled: the query timed out";
        assert_eq!(service.ends.cause(query).as_deref(), Some(cancelled));
        ended_once(&service, &executor, lost_sender);
        assert_eq!(
            *executor.aborted.lock().unwrap(),
            [(WEATHER_QUERY, cancelled.to_string())]
        );

        // The deadline first: the FE's cancel then adds nothing.
        let (service, executor, lost_sender) = weather_cn1_without_rows();
        dispatch_gather(&service);
        eventually("the deadline", || {
            !executor.aborted.lock().unwrap().is_empty()
        });
        cancel_query(&service, WEATHER_QUERY_ID, Some(Reason::Timeout), None);
        let timed_out = "query timed out after 1 s on this CN";
        assert_eq!(service.ends.cause(query).as_deref(), Some(timed_out));
        ended_once(&service, &executor, lost_sender);
        assert_eq!(
            *executor.aborted.lock().unwrap(),
            [(WEATHER_QUERY, timed_out.to_string())]
        );
    }

    #[test]
    fn a_deadline_leaves_a_query_that_finished_alone() {
        let service = SiriusComputeNodeService::new();
        let remaining = |query| {
            service
                .deadlines
                .remaining(FragmentInstanceId::from_halves(query, 0))
        };
        exec_ok(&service, &with_timeout(result_fragment(94), 1));
        fetch_all(&service, 94);
        assert_eq!(
            remaining(94),
            None,
            "its last row delivered, the query's deadline is gone"
        );
        std::thread::sleep(Duration::from_millis(1500));
        assert_eq!(
            service.ends.cause(FragmentInstanceId::from_halves(94, 0)),
            None,
            "not failed after the fact"
        );

        // A purged query's deadline goes with it.
        exec_ok(&service, &with_timeout(result_fragment(95), 1));
        assert!(remaining(95).is_some());
        service.fail_and_purge(FragmentInstanceId::from_halves(95, 0), "scan exploded");
        assert_eq!(remaining(95), None);
    }

    #[test]
    fn a_panic_failing_one_query_at_its_deadline_spares_the_others() {
        let (lost_sender, rows) = channel();
        let (service, _executor) = weather_cn1(
            &WEATHER_CNS,
            ExchangeRecorder {
                rows: Some(Mutex::new(rows)),
                panics_refusing: Some(FragmentInstanceId::from_halves(96, WEATHER_QUERY_LO)),
                ..ExchangeRecorder::default()
            },
        );
        for (query, timeout_s) in [(96, 1), (97, 2)] {
            let gather = waiting_gather(query, timeout_s);
            assert_eq!(dispatch(&service, &gather).status_code, TStatusCode::OK.0);
        }
        assert_eq!(
            fetch_error(&service, 97, WEATHER_QUERY_LO + 1),
            "query timed out after 2 s on this CN"
        );
        drop(lost_sender);
    }
}
