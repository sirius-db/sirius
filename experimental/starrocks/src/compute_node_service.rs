use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::fragment_executor::FragmentExecutor;
#[cfg(test)]
use crate::fragment_executor::StubExecutor;
use crate::proto::starrocks::{
    PExecBatchPlanFragmentsRequest, PExecBatchPlanFragmentsResult, PExecPlanFragmentRequest,
    PExecPlanFragmentResult, PFetchDataRequest, PFetchDataResult, PGetFileSchemaRequest,
    PGetFileSchemaResult, PSlotDescriptor, StatusPb, p_internal_service_brpc::PInternalService,
};
use crate::result_encoder::{self, ThriftBinary};
use crate::result_store::{
    DeliveryTicket, FetchOutcome, FragmentInstanceId, ResultStore, RootClaim, RootKey,
    RootReservation,
};
use sha2::{Digest, Sha256};
use starrocks_plan_translator::{PlanTranslator, TranslatedPlan};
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
            descriptor_tables: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

impl PInternalService for SiriusComputeNodeService {
    /// Handles a single FE-dispatched plan fragment thrift attachment: translate it, and for a
    /// root RESULT_SINK fragment execute it and buffer the rows for `fetch_data`. An OK status
    /// means the fragment was accepted (and, for a result fragment, executed and buffered).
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
            Ok(Err(err)) => Self::internal_error(err),
            Err(join_err) => {
                Self::internal_error(format!("fragment execution task panicked: {join_err}"))
            }
        };
        Ok(Self::exec_plan_result(status).into())
    }

    /// Handles FE batch fragment dispatch: translate every per-instance fragment and execute the
    /// RESULT_SINK roots among them.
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
            Ok(Ok(())) => Self::ok_status(),
            Ok(Err(err)) => Self::internal_error(err),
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
        let reply = match self.results.begin_fetch(id) {
            Ok(FetchOutcome::Rows(batch, ticket)) => Self::encode_rows(&*batch, ticket),
            Ok(FetchOutcome::Eos) => Ok(Self::fetch_data_result(1, true).into()),
            Err(reason) => Err(format!("{reason} for fragment instance {id}")),
        };
        // Packet sequence and EOS are only meaningful on a successful fetch.
        Ok(reply.unwrap_or_else(|error| {
            PFetchDataResult {
                status: Self::internal_error(error),
                ..Default::default()
            }
            .into()
        }))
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
    ) -> std::result::Result<(), String> {
        Self::ensure_binary_protocol(protocol)?;
        let params = Self::deserialize_binary::<TExecPlanFragmentParams>(attachment)
            .map_err(|err| format!("failed to deserialize TExecPlanFragmentParams: {err}"))?;
        self.process_fragment(&params, Some(attachment))
    }

    /// Translates one fragment and, when it is a supported RESULT_SINK root, executes it and
    /// buffers the rows for later `fetch_data`. Shared by single and batch dispatch so both paths
    /// produce fetchable results for a RESULT_SINK instance.
    fn process_fragment(
        &self,
        params: &TExecPlanFragmentParams,
        single_attachment: Option<&[u8]>,
    ) -> std::result::Result<(), String> {
        let survey = std::env::var_os("SIRIUS_CN_TRANSLATE_ONLY").is_some();
        // Claim before descriptor resolution: a conflicting root must not replace
        // the query's cached table either. Keep the guard on the blocking worker.
        let reservation = if !survey && Self::is_mysql_result_sink(params)? {
            let key = params.params.as_ref().map(RootKey::from).ok_or_else(|| {
                "RESULT_SINK fragment is missing a fragment_instance_id".to_string()
            })?;
            let digest = single_attachment.map(|bytes| Sha256::digest(bytes).into());
            match self.results.reserve_root(key, digest)? {
                RootClaim::ReplayOk => return Ok(()),
                RootClaim::Owner(reservation) => Some(reservation),
            }
        } else {
            None
        };
        let resolved = self.resolve_descriptor_table(params)?;
        let dump_seq = Self::dump_fragment(&resolved);
        // Survey mode: accept every fragment so the FE dispatches (and we dump) the whole
        // plan even when translation fails. Queries still fail at fetch_data.
        if survey {
            self.cache_descriptor_table(params)?;
            if let Err(err) = self.translate_fragment_logged(&resolved, dump_seq) {
                tracing::warn!(error = %err, "translate-only mode: accepting untranslatable fragment");
            }
            return Ok(());
        }
        let translated = self.translate_fragment_logged(&resolved, dump_seq)?;
        self.cache_descriptor_table(params)?;
        if let Some(reservation) = reservation {
            self.execute_and_buffer(reservation, &translated)?;
        }
        Ok(())
    }

    /// Resolve references without publishing an unvalidated first table.
    fn resolve_descriptor_table(
        &self,
        params: &TExecPlanFragmentParams,
    ) -> std::result::Result<TExecPlanFragmentParams, String> {
        let mut resolved = params.clone();
        if let (Some(exec), Some(_), Some(desc)) =
            (&params.params, &params.fragment, &params.desc_tbl)
            && desc.is_cached == Some(true)
        {
            let query_id = FragmentInstanceId::from(&exec.query_id);
            resolved.desc_tbl = Some(
                self.descriptor_tables
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .get(&query_id)
                    .cloned()
                    .ok_or_else(|| format!("descriptor table cache miss for query {query_id}"))?,
            );
        }
        Ok(resolved)
    }

    /// Only an explicit false publishes a query table. True references it;
    /// an unset flag keeps the table local to this fragment.
    fn cache_descriptor_table(&self, params: &TExecPlanFragmentParams) -> Result<(), String> {
        // Incremental ranges reuse the instance id but carry no fragment.
        let (Some(exec), Some(fragment), Some(desc)) =
            (&params.params, &params.fragment, &params.desc_tbl)
        else {
            return Ok(());
        };
        // Order the role check with shared writes, but enforce it for all scopes.
        let cache = (desc.is_cached == Some(false)).then(|| {
            self.descriptor_tables
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        });
        if fragment
            .output_sink
            .as_ref()
            .is_none_or(|sink| sink.type_ != TDataSinkType::RESULT_SINK)
            && self
                .results
                .has_root(FragmentInstanceId::from(&exec.fragment_instance_id))
        {
            return Err("non-result fragment conflicts with a root instance".into());
        }
        let Some(mut cache) = cache else {
            return Ok(());
        };
        let query_id = FragmentInstanceId::from(&exec.query_id);
        let Some(current) = cache.get(&query_id) else {
            cache.insert(query_id, desc.clone());
            return Ok(());
        };
        if current != desc {
            return Err(format!("conflicting descriptor table for query {query_id}"));
        }
        Ok(())
    }

    /// Writes the received fragment params to `$SIRIUS_CN_DUMP_FRAGMENTS/fragment-<seq>.txt`
    /// (debug format) for offline plan analysis. No-op when the variable is unset.
    fn dump_fragment(params: &TExecPlanFragmentParams) -> Option<u64> {
        use std::sync::atomic::{AtomicU64, Ordering};
        let Ok(dir) = std::env::var("SIRIUS_CN_DUMP_FRAGMENTS") else {
            return None;
        };
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::path::Path::new(&dir).join(format!("fragment-{seq:04}.txt"));
        if let Err(err) = std::fs::write(&path, format!("{params:#?}")) {
            tracing::warn!(error = %err, path = %path.display(), "failed to dump fragment params");
        }
        Some(seq)
    }

    /// Publish only after both execution and encoding succeed.
    fn execute_and_buffer(
        &self,
        reservation: RootReservation<'_>,
        translated: &TranslatedPlan,
    ) -> std::result::Result<(), String> {
        let result = self.executor.execute(translated)?;
        let batch = result_encoder::MysqlResultEncoder::encode(&result.batches, 0)?;
        reservation.publish(batch)?;
        Ok(())
    }

    /// Deserializes a FE batch attachment and merges common params into each instance.
    fn translate_batch_attachment(
        &self,
        protocol: Option<&str>,
        attachment: &[u8],
    ) -> std::result::Result<(), String> {
        Self::ensure_binary_protocol(protocol)?;
        let batch = Self::deserialize_binary::<TExecBatchPlanFragmentsParams>(attachment)
            .map_err(|err| format!("failed to deserialize TExecBatchPlanFragmentsParams: {err}"))?;
        let common = batch
            .common_param
            .as_ref()
            .ok_or_else(|| "TExecBatchPlanFragmentsParams.common_param is missing".to_string())?;
        let instances = batch.unique_param_per_instance.as_ref().ok_or_else(|| {
            "TExecBatchPlanFragmentsParams.unique_param_per_instance is missing".to_string()
        })?;

        if instances.is_empty() {
            return Err(
                "TExecBatchPlanFragmentsParams.unique_param_per_instance is empty".to_string(),
            );
        }

        for (idx, instance) in instances.iter().enumerate() {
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

            self.process_fragment(&params, None)
                .map_err(|err| format!("fragment {idx}: {err}"))?;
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
    ) -> std::result::Result<TranslatedPlan, String> {
        let translated = self
            .translator
            .translate_fragment(params)
            .map_err(|err| err.to_string())?;
        info!(
            output_names = ?translated.output_names,
            plan = ?translated.plan,
            "translated StarRocks plan fragment"
        );
        Self::dump_substrait(&translated, dump_seq);
        Ok(translated)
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

    fn encode_rows(
        batch: &impl ThriftBinary,
        ticket: DeliveryTicket,
    ) -> Result<crate::prpc::Reply<PFetchDataResult>, String> {
        let bytes = batch.to_binary()?;
        Ok(
            crate::prpc::Reply::with_attachment(Self::fetch_data_result(0, false), bytes)
                .on_written(move || ticket.written()),
        )
    }

    fn fetch_data_result(packet_seq: i64, eos: bool) -> PFetchDataResult {
        PFetchDataResult {
            status: Self::ok_status(),
            packet_seq: Some(packet_seq),
            eos: Some(eos),
            query_statistics: None,
        }
    }

    /// StarRocks OK status for a successful RPC.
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::task::{Context, Poll, Waker};
    use std::time::Duration;

    use arrow_array::{ArrayRef, Int32Array, RecordBatch, UInt32Array};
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
    use tokio::io::AsyncWrite;
    use tower::{Service, ServiceExt};

    use super::*;
    use crate::{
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

    fn root_params() -> TExecPlanFragmentParams {
        let mut params = supported_fragment();
        params.fragment.as_mut().unwrap().output_sink = Some(result_sink());
        params.params = Some(exec_params(TUniqueId::new(0, 1), TUniqueId::new(0, 7)));
        params
    }

    fn dispatch(service: &SiriusComputeNodeService, params: &TExecPlanFragmentParams) -> StatusPb {
        let exec = route(
            service,
            methods::EXEC_PLAN_FRAGMENT,
            PExecPlanFragmentRequest {
                attachment_protocol: Some("binary".to_string()),
            }
            .encode_to_vec(),
            serialize_binary(params),
        );
        PExecPlanFragmentResult::decode(exec.body.as_slice())
            .unwrap()
            .status
    }

    fn dispatch_batch(
        service: &SiriusComputeNodeService,
        instances: Vec<TExecPlanFragmentParams>,
    ) -> StatusPb {
        // Synthetic unique entries carry resolved tables, not FE cached placeholders.
        let batch = TExecBatchPlanFragmentsParams::new(Some(supported_fragment()), Some(instances));
        let reply = route(
            service,
            methods::EXEC_BATCH_PLAN_FRAGMENTS,
            PExecBatchPlanFragmentsRequest::default().encode_to_vec(),
            serialize_binary(&batch),
        );
        PExecBatchPlanFragmentsResult::decode(reply.body.as_slice())
            .unwrap()
            .status
            .unwrap()
    }

    #[test]
    fn exec_plan_fragment_executes_result_sink_and_fetch_data_drains_it() {
        let service = SiriusComputeNodeService::new();
        assert_eq!(
            dispatch(&service, &root_params()).status_code,
            TStatusCode::OK.0
        );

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
        write_reply(first);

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

    #[derive(Debug)]
    enum FirstCall {
        Run,
        Pause(mpsc::Sender<()>, Mutex<mpsc::Receiver<()>>),
        Fail,
        Panic,
        Unencodable,
    }

    #[derive(Debug)]
    struct CountingExecutor {
        calls: AtomicUsize,
        first: FirstCall,
    }

    impl FragmentExecutor for CountingExecutor {
        fn execute(&self, _: &TranslatedPlan) -> Result<FragmentResult, String> {
            // Return the call number so replacing rows is visible even for identical plans.
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            let mut column: ArrayRef = Arc::new(Int32Array::from(vec![n as i32]));
            if n == 1 {
                match &self.first {
                    FirstCall::Run => {}
                    FirstCall::Pause(entered, release) => {
                        entered.send(()).unwrap();
                        release
                            .lock()
                            .unwrap()
                            .recv_timeout(Duration::from_secs(10))
                            .unwrap();
                    }
                    FirstCall::Fail => return Err("execution failed".into()),
                    FirstCall::Panic => panic!("executor unwound"),
                    FirstCall::Unencodable => column = Arc::new(UInt32Array::from(vec![1])),
                }
            }
            let batch = RecordBatch::try_from_iter([("n", column)]).unwrap();
            Ok(FragmentResult::new(vec![batch]))
        }
    }

    fn counting_service(first: FirstCall) -> (SiriusComputeNodeService, Arc<CountingExecutor>) {
        let executor = Arc::new(CountingExecutor {
            calls: AtomicUsize::new(0),
            first,
        });
        (
            SiriusComputeNodeService::with_executor(executor.clone()),
            executor,
        )
    }

    fn write_reply(response: prpc::Response) {
        let frame = prpc::Frame::response_frame(Some(42), Ok(response));
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(frame.write_async(&mut tokio::io::sink()))
            .unwrap();
    }

    fn decode_single_row(body: &[u8], attachment: &[u8]) -> Vec<u8> {
        let result = PFetchDataResult::decode(body).unwrap();
        assert_eq!(result.status.status_code, TStatusCode::OK.0);
        assert_eq!((result.packet_seq, result.eos), (Some(0), Some(false)));
        let batch =
            SiriusComputeNodeService::deserialize_binary::<TResultBatch>(attachment).unwrap();
        assert_eq!(batch.rows.len(), 1);
        batch.rows.into_iter().next().unwrap()
    }

    fn fetch_row(service: &SiriusComputeNodeService, hi: i64) -> Vec<u8> {
        let response = route(service, methods::FETCH_DATA, fetch_request(hi, 7), vec![]);
        let row = decode_single_row(&response.body, &response.attachment);
        write_reply(response);
        row
    }

    fn fetch_frame(service: &SiriusComputeNodeService) -> prpc::Frame {
        let response = route(service, methods::FETCH_DATA, fetch_request(0, 7), vec![]);
        let result = PFetchDataResult::decode(response.body.as_slice()).unwrap();
        assert_eq!(result.status.status_code, TStatusCode::OK.0);
        assert_eq!((result.packet_seq, result.eos), (Some(0), Some(false)));
        assert!(!response.attachment.is_empty());
        prpc::Frame::response_frame(Some(42), Ok(response))
    }

    fn assert_fetch_error(service: &SiriusComputeNodeService, reason: &str) {
        let response = route(service, methods::FETCH_DATA, fetch_request(0, 7), vec![]);
        let result = PFetchDataResult::decode(response.body.as_slice()).unwrap();
        assert_ne!(result.status.status_code, TStatusCode::OK.0);
        assert_eq!((result.packet_seq, result.eos), (None, None));
        assert!(result.status.error_msgs[0].contains(reason), "{result:?}");
        assert!(response.attachment.is_empty());
    }

    #[test]
    fn fetch_delivery_serialization_error_fails_the_slot() {
        struct BrokenBatch;
        impl ThriftBinary for BrokenBatch {
            fn to_binary(&self) -> Result<Vec<u8>, String> {
                Err("serialization failed".into())
            }
        }

        let service = SiriusComputeNodeService::new();
        assert_eq!(
            dispatch(&service, &root_params()).status_code,
            TStatusCode::OK.0
        );
        let id = FragmentInstanceId::from_halves(0, 7);
        let FetchOutcome::Rows(_, ticket) = service.results.begin_fetch(id).unwrap() else {
            panic!("expected rows");
        };
        let err = SiriusComputeNodeService::encode_rows(&BrokenBatch, ticket).unwrap_err();
        assert_eq!(err, "serialization failed");
        assert_fetch_error(&service, "delivery failed");
    }

    #[test]
    fn fetch_delivery_dropped_response_does_not_report_eos() {
        let service = SiriusComputeNodeService::new();
        assert_eq!(
            dispatch(&service, &root_params()).status_code,
            TStatusCode::OK.0
        );
        drop(fetch_frame(&service));
        assert_fetch_error(&service, "delivery failed");
    }

    #[test]
    fn fetch_delivery_cancelled_during_write_does_not_report_eos() {
        let service = SiriusComputeNodeService::new();
        assert_eq!(
            dispatch(&service, &root_params()).status_code,
            TStatusCode::OK.0
        );
        let (mut writer, _reader) = tokio::io::duplex(1);
        {
            // A full one-byte pipe suspends write_all. Dropping the future models
            // the shutdown branch of the connection's select!.
            let frame = fetch_frame(&service);
            let mut write = std::pin::pin!(frame.write_async(&mut writer));
            assert!(
                write
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            );
            assert_fetch_error(&service, "in progress");
        }
        assert_fetch_error(&service, "delivery failed");
    }

    #[derive(Clone, Copy, Debug)]
    enum WriteMode {
        FailAfter(usize),
        FailFlush,
        Chunked(usize),
    }

    struct TestWriter {
        mode: WriteMode,
        bytes: Vec<u8>,
        flushes: usize,
    }

    impl TestWriter {
        fn new(mode: WriteMode) -> Self {
            Self {
                mode,
                bytes: Vec::new(),
                flushes: 0,
            }
        }
    }

    impl AsyncWrite for TestWriter {
        fn poll_write(
            mut self: Pin<&mut Self>,
            _: &mut Context<'_>,
            bytes: &[u8],
        ) -> Poll<io::Result<usize>> {
            let limit = match self.mode {
                WriteMode::FailAfter(n) if self.bytes.len() == n => {
                    return Poll::Ready(Err(io::ErrorKind::BrokenPipe.into()));
                }
                WriteMode::FailAfter(n) => n - self.bytes.len(),
                WriteMode::FailFlush => usize::MAX,
                WriteMode::Chunked(n) => n,
            };
            let n = limit.min(bytes.len());
            self.bytes.extend_from_slice(&bytes[..n]);
            Poll::Ready(Ok(n))
        }

        fn poll_flush(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            self.flushes += 1;
            if matches!(self.mode, WriteMode::FailFlush) {
                return Poll::Ready(Err(io::ErrorKind::BrokenPipe.into()));
            }
            Poll::Ready(Ok(()))
        }

        fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    #[test]
    fn fetch_delivery_write_or_flush_failure_never_replays_rows() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        for mode in [
            WriteMode::FailAfter(0),
            WriteMode::FailAfter(1),
            WriteMode::FailFlush,
            WriteMode::Chunked(0),
        ] {
            let service = SiriusComputeNodeService::new();
            assert_eq!(
                dispatch(&service, &root_params()).status_code,
                TStatusCode::OK.0
            );
            let frame = fetch_frame(&service);
            let frame_len = frame.encode().unwrap().len();
            let mut writer = TestWriter::new(mode);
            let err = runtime
                .block_on(frame.write_async(&mut writer))
                .unwrap_err();
            let (written, flushes, kind) = match mode {
                WriteMode::FailAfter(n) => (n, 0, io::ErrorKind::BrokenPipe),
                WriteMode::FailFlush => (frame_len, 1, io::ErrorKind::BrokenPipe),
                WriteMode::Chunked(_) => (0, 0, io::ErrorKind::WriteZero),
            };
            assert_eq!(
                err.downcast_ref::<io::Error>().unwrap().kind(),
                kind,
                "{mode:?}"
            );
            assert_eq!(
                (writer.bytes.len(), writer.flushes),
                (written, flushes),
                "{mode:?}"
            );
            assert_fetch_error(&service, "delivery failed");
            assert_ne!(
                dispatch(&service, &root_params()).status_code,
                TStatusCode::OK.0
            );
            assert_fetch_error(&service, "delivery failed");
        }
    }

    #[test]
    fn fetch_delivery_only_reports_eos_after_write() {
        let (service, executor) = counting_service(FirstCall::Run);
        let root = root_params();
        assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
        let frame = fetch_frame(&service);
        assert_fetch_error(&service, "in progress");
        assert_ne!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
        let mut other = root.clone();
        other.params.as_mut().unwrap().fragment_instance_id.hi = 1;
        assert_eq!(dispatch(&service, &other).status_code, TStatusCode::OK.0);
        assert_eq!(fetch_row(&service, 1), [1, b'2']);
        assert_eq!(executor.calls.load(Ordering::SeqCst), 2);

        // Force write_all to finish the frame through repeated short writes.
        let mut writer = TestWriter::new(WriteMode::Chunked(1));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        runtime.block_on(frame.write_async(&mut writer)).unwrap();
        assert_eq!(writer.flushes, 1);
        let mut bytes = writer.bytes.as_slice();
        let written = prpc::Frame::read(&mut bytes).unwrap().unwrap();
        assert!(bytes.is_empty());
        assert_eq!(written.correlation_id(), Some(42));
        let (body, attachment) = written.response_payload();
        assert_eq!(decode_single_row(body, attachment), [1, b'1']);
        let response = route(&service, methods::FETCH_DATA, fetch_request(0, 7), vec![]);
        let result = PFetchDataResult::decode(response.body.as_slice()).unwrap();
        assert_eq!(result.status.status_code, TStatusCode::OK.0);
        assert_eq!((result.packet_seq, result.eos), (Some(1), Some(true)));
    }

    #[test]
    fn duplicate_root_preserves_unfetched_rows() {
        let (service, executor) = counting_service(FirstCall::Run);
        let root = root_params();
        for _ in 0..2 {
            assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
        }
        assert_eq!(fetch_row(&service, 0), [1, b'1']);
        assert_eq!(executor.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn duplicate_root_does_not_restart_after_fetch_or_eos() {
        let (service, executor) = counting_service(FirstCall::Run);
        let root = root_params();
        assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
        assert_eq!(fetch_row(&service, 0), [1, b'1']);
        for _ in 0..2 {
            assert_ne!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
            let response = route(&service, methods::FETCH_DATA, fetch_request(0, 7), vec![]);
            let result = PFetchDataResult::decode(response.body.as_slice()).unwrap();
            assert_eq!(result.status.status_code, TStatusCode::OK.0);
            assert_eq!((result.packet_seq, result.eos), (Some(1), Some(true)));
            assert!(response.attachment.is_empty());
        }
        assert_eq!(executor.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn duplicate_root_cannot_change_descriptor_or_take_another_attempts_rows() {
        let (service, executor) = counting_service(FirstCall::Run);
        let mut root = root_params();
        assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
        let mut changed = root.clone();
        changed.desc_tbl = Some(tpch_desc_table());
        assert_ne!(dispatch(&service, &changed).status_code, TStatusCode::OK.0);
        changed.desc_tbl = Some(TDescriptorTable::new(None, vec![], None, Some(true)));
        assert_eq!(
            service.resolve_descriptor_table(&changed).unwrap().desc_tbl,
            root.desc_tbl
        );

        root.params.as_mut().unwrap().query_id.hi = 1;
        assert_ne!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
        root.params.as_mut().unwrap().fragment_instance_id.hi = 1;
        assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
        assert_eq!(fetch_row(&service, 1), [1, b'2']);
        assert_eq!(fetch_row(&service, 0), [1, b'1']);
        assert_eq!(executor.calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn duplicate_root_cannot_execute_while_owner_runs_even_via_batch() {
        let (entered, ready) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let (service, executor) = counting_service(FirstCall::Pause(entered, Mutex::new(resume)));
        let owner = service.clone();
        let thread = std::thread::spawn(move || dispatch(&owner, &root_params()));
        ready.recv_timeout(Duration::from_secs(5)).unwrap();
        let root = root_params();
        let single = dispatch(&service, &root);
        let batch = dispatch_batch(&service, vec![root]);
        release.send(()).unwrap();
        assert_eq!(thread.join().unwrap().status_code, TStatusCode::OK.0);
        assert_ne!(single.status_code, TStatusCode::OK.0);
        assert_ne!(batch.status_code, TStatusCode::OK.0);
        assert_eq!(executor.calls.load(Ordering::SeqCst), 1);
        assert_eq!(fetch_row(&service, 0), [1, b'1']);
    }

    #[test]
    fn duplicate_root_can_retry_after_execution_or_encoding_error() {
        for failure in [FirstCall::Fail, FirstCall::Unencodable] {
            let (service, executor) = counting_service(failure);
            let root = root_params();
            assert_ne!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
            let response = route(&service, methods::FETCH_DATA, fetch_request(0, 7), vec![]);
            let result = PFetchDataResult::decode(response.body.as_slice()).unwrap();
            assert_ne!(result.status.status_code, TStatusCode::OK.0);

            // Check the shared table before the root retry can repopulate it.
            let mut sibling = fragment_params(
                Some(scan_plan(0, 0)),
                Some(TDescriptorTable::new(None, vec![], None, Some(true))),
            );
            sibling.params = Some(exec_params(TUniqueId::new(0, 1), TUniqueId::new(0, 8)));
            assert_eq!(dispatch(&service, &sibling).status_code, TStatusCode::OK.0);
            assert_eq!(executor.calls.load(Ordering::SeqCst), 1);

            assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
            assert_eq!(fetch_row(&service, 0), [1, b'2']);
            assert_eq!(executor.calls.load(Ordering::SeqCst), 2);
        }
    }

    #[test]
    fn duplicate_root_role_change_cannot_replace_a_siblings_descriptors() {
        let (service, executor) = counting_service(FirstCall::Run);
        let mut root = root_params();
        root.desc_tbl = Some(tpch_desc_table());
        assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);

        let mut changed = supported_fragment();
        changed.params = root.params.clone();
        let conflict = dispatch(&service, &changed);
        let mut sibling = fragment_params(
            Some(scan_plan(1, 1)),
            Some(TDescriptorTable::new(None, vec![], None, Some(true))),
        );
        sibling.params = Some(exec_params(TUniqueId::new(0, 1), TUniqueId::new(0, 8)));
        let dependent = dispatch(&service, &sibling);
        assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
        assert_eq!(fetch_row(&service, 0), [1, b'1']);
        assert_eq!(executor.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            dependent.status_code,
            TStatusCode::OK.0,
            "conflict={conflict:?}, sibling={dependent:?}"
        );
        assert_ne!(conflict.status_code, TStatusCode::OK.0);
        assert_eq!(
            service.resolve_descriptor_table(&sibling).unwrap().desc_tbl,
            root.desc_tbl
        );
    }

    #[test]
    fn duplicate_root_replay_preserves_descriptors_after_another_instance_fails() {
        let (service, executor) = counting_service(FirstCall::Run);
        let mut root = root_params();
        root.desc_tbl = Some(tpch_desc_table());
        assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);

        let mut bad = root_params();
        bad.params.as_mut().unwrap().fragment_instance_id.lo = 8;
        bad.fragment.as_mut().unwrap().plan = None;
        assert_ne!(dispatch(&service, &bad).status_code, TStatusCode::OK.0);
        assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);

        let mut sibling = fragment_params(
            Some(scan_plan(1, 1)),
            Some(TDescriptorTable::new(None, vec![], None, Some(true))),
        );
        sibling.params = Some(exec_params(TUniqueId::new(0, 1), TUniqueId::new(0, 9)));
        let status = dispatch(&service, &sibling);
        assert_eq!(fetch_row(&service, 0), [1, b'1']);
        assert_eq!(executor.calls.load(Ordering::SeqCst), 1);
        assert_eq!(status.status_code, TStatusCode::OK.0, "{status:?}");
    }

    #[test]
    fn duplicate_root_invalid_first_plan_does_not_seed_the_query_cache() {
        let (service, executor) = counting_service(FirstCall::Run);
        let mut invalid = root_params();
        invalid.fragment.as_mut().unwrap().plan = None;
        assert_ne!(dispatch(&service, &invalid).status_code, TStatusCode::OK.0);
        let mut root = root_params();
        root.desc_tbl = Some(TDescriptorTable::new(None, vec![], None, Some(true)));
        let miss = dispatch(&service, &root);
        assert_ne!(miss.status_code, TStatusCode::OK.0);
        assert!(miss.error_msgs[0].contains("descriptor table cache miss"));
        root.desc_tbl = Some(tpch_desc_table());
        assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
        assert_eq!(fetch_row(&service, 0), [1, b'1']);
        assert_eq!(executor.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn duplicate_root_conflicting_table_cannot_execute_while_a_sibling_runs() {
        let (entered, ready) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let (service, executor) = counting_service(FirstCall::Pause(entered, Mutex::new(resume)));
        let owner = service.clone();
        let thread = std::thread::spawn(move || dispatch(&owner, &root_params()));
        ready.recv_timeout(Duration::from_secs(5)).unwrap();

        let mut other = root_params();
        other.params.as_mut().unwrap().fragment_instance_id.hi = 1;
        other.desc_tbl = Some(tpch_desc_table());
        let conflict = dispatch(&service, &other);
        release.send(()).unwrap();
        assert_eq!(thread.join().unwrap().status_code, TStatusCode::OK.0);
        assert_ne!(conflict.status_code, TStatusCode::OK.0);
        assert!(conflict.error_msgs[0].contains("conflicting descriptor table"));
        assert_eq!(executor.calls.load(Ordering::SeqCst), 1);
        // A matching full table must still be accepted after the conflicting claim rolls back.
        other.desc_tbl = Some(desc_table());
        assert_eq!(dispatch(&service, &other).status_code, TStatusCode::OK.0);
        assert_eq!(fetch_row(&service, 1), [1, b'2']);
        assert_eq!(fetch_row(&service, 0), [1, b'1']);
    }

    #[test]
    fn duplicate_root_does_not_classify_incremental_ranges_as_an_initial_dispatch() {
        let service = SiriusComputeNodeService::new();
        let mut update = root_params();
        assert_eq!(dispatch(&service, &update).status_code, TStatusCode::OK.0);
        update.fragment = None;
        update.desc_tbl = None;
        let status = dispatch(&service, &update);
        assert_ne!(status.status_code, TStatusCode::OK.0);
        assert!(
            status.error_msgs[0].contains("missing required field fragment"),
            "{status:?}"
        );
    }

    #[test]
    fn duplicate_root_can_retry_after_cache_miss_or_translation_failure() {
        let root = root_params();
        let mut miss = root.clone();
        miss.desc_tbl = Some(TDescriptorTable::new(None, vec![], None, Some(true)));
        let mut invalid = root.clone();
        invalid.fragment.as_mut().unwrap().plan = None;
        for (request, reason) in [
            (miss, "descriptor table cache miss"),
            (invalid, "missing required field plan"),
        ] {
            let (service, executor) = counting_service(FirstCall::Run);
            let error = dispatch(&service, &request);
            assert_ne!(error.status_code, TStatusCode::OK.0);
            assert!(error.error_msgs[0].contains(reason), "{error:?}");
            assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
            assert_eq!(fetch_row(&service, 0), [1, b'1']);
            assert_eq!(executor.calls.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn duplicate_root_can_retry_after_worker_unwinds() {
        let (service, executor) = counting_service(FirstCall::Panic);
        let root = root_params();
        let error = dispatch(&service, &root);
        assert_ne!(error.status_code, TStatusCode::OK.0);
        assert!(error.error_msgs[0].contains("task panicked"), "{error:?}");
        assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
        assert_eq!(fetch_row(&service, 0), [1, b'2']);
        assert_eq!(executor.calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn duplicate_root_cannot_take_over_when_the_caller_stops_waiting() {
        let (entered, ready) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let (service, executor) = counting_service(FirstCall::Pause(entered, Mutex::new(resume)));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let mut router = PInternalServiceRouter::new(service.clone());
        let root = root_params();
        let request = prpc::Request::new(
            SERVICE_NAME,
            methods::EXEC_PLAN_FRAGMENT,
            PExecPlanFragmentRequest::default().encode_to_vec(),
            serialize_binary(&root),
        );
        let mut caller = router.call(request);
        runtime.block_on(std::future::poll_fn(|cx| {
            assert!(caller.as_mut().poll(cx).is_pending());
            std::task::Poll::Ready(())
        }));
        ready.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(caller);
        let duplicate = dispatch(&service, &root);
        release.send(()).unwrap();
        drop(runtime); // Wait for the detached blocking worker to finish publishing.
        assert_ne!(duplicate.status_code, TStatusCode::OK.0);
        assert_eq!(fetch_row(&service, 0), [1, b'1']);
        assert_eq!(executor.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn duplicate_root_preserves_published_rows_after_partial_batch_failure() {
        let (service, executor) = counting_service(FirstCall::Run);
        let mut root = root_params();
        let mut bad = root.clone();
        bad.params.as_mut().unwrap().fragment_instance_id.lo = 8;
        bad.fragment.as_mut().unwrap().plan = None;
        let batch = vec![root.clone(), bad];
        let first = dispatch_batch(&service, batch.clone());
        assert_ne!(first.status_code, TStatusCode::OK.0);
        assert!(
            first.error_msgs[0].contains("fragment 1:")
                && first.error_msgs[0].contains("missing required field plan"),
            "{first:?}"
        );
        let replay = dispatch_batch(&service, batch);
        assert_ne!(replay.status_code, TStatusCode::OK.0);
        assert!(replay.error_msgs[0].contains("fragment 0:"), "{replay:?}");
        assert_ne!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
        root.params = Some(exec_params(TUniqueId::new(1, 1), TUniqueId::new(1, 7)));
        assert_eq!(
            dispatch_batch(&service, vec![root.clone()]).status_code,
            TStatusCode::OK.0
        );
        assert_ne!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
        assert_eq!(fetch_row(&service, 1), [1, b'2']);
        assert_eq!(fetch_row(&service, 0), [1, b'1']);
        assert_eq!(executor.calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn duplicate_root_single_cannot_vouch_for_a_batch() {
        let (service, executor) = counting_service(FirstCall::Run);
        let root = root_params();
        assert_eq!(dispatch(&service, &root).status_code, TStatusCode::OK.0);
        assert_ne!(
            dispatch_batch(&service, vec![root]).status_code,
            TStatusCode::OK.0
        );
        assert_eq!(fetch_row(&service, 0), [1, b'1']);
        assert_eq!(executor.calls.load(Ordering::SeqCst), 1);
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
        write_reply(fetched);
    }

    #[test]
    fn fragment_local_descriptors_are_independent_within_a_query() {
        let (service, executor) = counting_service(FirstCall::Run);
        let mut first = root_params();
        first.desc_tbl.as_mut().unwrap().is_cached = None;
        let mut second = first.clone();
        second.params.as_mut().unwrap().fragment_instance_id.hi = 1;
        second.desc_tbl = Some(tpch_desc_table());
        second.desc_tbl.as_mut().unwrap().is_cached = None;
        second.fragment.as_mut().unwrap().plan = Some(scan_plan(1, 1));

        assert_eq!(dispatch(&service, &first).status_code, TStatusCode::OK.0);
        let status = dispatch(&service, &second);
        assert_eq!(status.status_code, TStatusCode::OK.0, "{status:?}");
        let mut changed = first.clone();
        changed.fragment.as_mut().unwrap().output_sink = None;
        assert_ne!(dispatch(&service, &changed).status_code, TStatusCode::OK.0);
        assert_eq!(dispatch(&service, &first).status_code, TStatusCode::OK.0);
        assert_eq!(fetch_row(&service, 0), [1, b'1']);
        assert_eq!(fetch_row(&service, 1), [1, b'2']);
        assert_eq!(executor.calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn fragment_local_descriptors_neither_seed_nor_replace_the_query_cache() {
        let service = SiriusComputeNodeService::new();
        let mut local = supported_fragment();
        local.params = Some(exec_params(TUniqueId::new(0, 1), TUniqueId::new(0, 8)));
        local.desc_tbl.as_mut().unwrap().is_cached = None;
        assert_eq!(dispatch(&service, &local).status_code, TStatusCode::OK.0);
        let mut reference = root_params();
        reference.desc_tbl = Some(TDescriptorTable::new(None, vec![], None, Some(true)));
        let miss = dispatch(&service, &reference);
        assert_ne!(miss.status_code, TStatusCode::OK.0);
        assert!(miss.error_msgs[0].contains("descriptor table cache miss"));

        let mut shared = supported_fragment();
        shared.params = Some(exec_params(TUniqueId::new(0, 1), TUniqueId::new(0, 9)));
        shared.desc_tbl = Some(tpch_desc_table());
        assert_eq!(dispatch(&service, &shared).status_code, TStatusCode::OK.0);
        local.params.as_mut().unwrap().fragment_instance_id.lo = 10;
        assert_eq!(dispatch(&service, &local).status_code, TStatusCode::OK.0);
        reference.fragment.as_mut().unwrap().plan = Some(scan_plan(1, 1));
        assert_eq!(
            dispatch(&service, &reference).status_code,
            TStatusCode::OK.0
        );
    }

    #[test]
    fn cached_descriptor_reference_uses_the_query_table_even_with_inline_fields() {
        let service = SiriusComputeNodeService::new();
        let mut reference = root_params();
        reference.desc_tbl.as_mut().unwrap().is_cached = Some(true);
        let miss = dispatch(&service, &reference);
        assert_ne!(miss.status_code, TStatusCode::OK.0);
        assert!(miss.error_msgs[0].contains("descriptor table cache miss"));

        let mut shared = supported_fragment();
        shared.params = Some(exec_params(TUniqueId::new(0, 1), TUniqueId::new(0, 8)));
        shared.desc_tbl = Some(tpch_desc_table());
        assert_eq!(dispatch(&service, &shared).status_code, TStatusCode::OK.0);
        reference.fragment.as_mut().unwrap().plan = Some(scan_plan(1, 1));
        assert_eq!(
            dispatch(&service, &reference).status_code,
            TStatusCode::OK.0
        );
    }

    #[test]
    fn cached_descriptor_reference_reuses_query_descriptor_table() {
        let service = SiriusComputeNodeService::new();
        let query_id = TUniqueId::new(4, 2);

        let mut initial = supported_fragment();
        initial.params = Some(exec_params(query_id.clone(), TUniqueId::new(4, 3)));
        assert_eq!(dispatch(&service, &initial).status_code, TStatusCode::OK.0);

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
        // JobSpec explicitly marks full query-scoped tables as not yet cached.
        TDescriptorTable::new(
            Some(vec![
                slot(1, 0, 0, "id", scalar_type(TPrimitiveType::BIGINT)),
                slot(2, 0, 1, "name", scalar_type(TPrimitiveType::VARCHAR)),
            ]),
            vec![TTupleDescriptor::new(Some(0), None, None, Some(100), None)],
            Some(vec![table_descriptor(100, "tpch", "users", 2)]),
            Some(false),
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
            Some(false),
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
