//! GPU-backed fragment executor: owns the Sirius engine on a dedicated thread.
//!
//! [`sirius_ffi::SiriusContext`] is `!Send`/`!Sync` and the engine serializes queries through a single
//! process-global context, so the context is created, used, and dropped on one dedicated thread.
//! [`SiriusEngine`] talks to that thread over channels — which are `Send`/`Sync` and carry only
//! owned data — so it satisfies `dyn FragmentExecutor: Send + Sync` without ever moving the
//! context across threads.
//!
//! The seam is synchronous (see [`FragmentExecutor`]): `run_fragment` blocks the caller until the
//! fragment returns. A fragment with no edge on the engine's exchange runs on the engine thread,
//! one at a time, and its whole result is materialized before it returns.
//!
//! In exchange mode ([`EngineTransport::Exchange`]) a fragment's output goes to the workers of its
//! destinations through the engine's exchange, and its exchange inputs arrive there. The engine
//! thread only builds such a fragment. Its run goes to a thread of its own, so a receiver that
//! waits for its senders keeps neither a sender on this CN nor the end of a query from the engine
//! thread.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use sirius_ffi::SiriusContext;
use starrocks_plan_translator::{StreamInputSchema, TranslatedPlan};
use tracing::{info, warn};

use crate::fragment_executor::{
    ExchangeEdges, ExchangeRouting, FragmentExecutor, FragmentResult, FragmentRun, QueryGroup,
};
use crate::result_store::FragmentInstanceId;
use crate::running_query::RunningQuery;

/// One fragment execution handed to the engine thread.
struct ExecuteRequest {
    /// Serialized Substrait plan bytes.
    plan: Vec<u8>,
    /// Schema of every exchange this plan reads as a stream.
    stream_inputs: Vec<StreamInputSchema>,
    /// The query the fragment belongs to, so a run of it queued behind its purge never starts.
    query: Option<FragmentInstanceId>,
    /// Exchange mode: the fragment's edges on the engine's exchange.
    exchange: Option<ExchangeEdges>,
    /// Exchange mode: the engine's query group the run joins.
    group: Option<QueryGroup>,
    /// Channel the result (or a flattened error) is sent back on.
    respond: Sender<Result<Option<FragmentResult>, String>>,
}

/// One request to the engine thread, the only one that touches the context.
enum EngineRequest {
    Run(ExecuteRequest),
    /// Stop the engine's query group `query`. Nobody waits for it.
    CancelQuery {
        query: u64,
        reason: String,
        normal_end: bool,
    },
    /// Fail exchange query `query` on every worker. Nobody waits for it.
    AbortExchangeQuery {
        query: u64,
        reason: String,
    },
    /// Drop what the exchange keeps for `query`, once the batches this worker sent for it are
    /// taken, which it waits up to a minute for. Nobody waits for it.
    EndExchangeQuery {
        query: u64,
    },
}

/// What carries rows between this CN's engine and the other CNs'.
pub enum EngineTransport {
    /// Nothing: this CN runs only fragments with no exchange.
    None,
    /// The engine's own exchange (exchange mode): this engine is worker `worker` of `peers`, every
    /// worker's exchange listener as `host:port` in worker order.
    Exchange { peers: Vec<String>, worker: u32 },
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
    requests: Mutex<Option<Sender<EngineRequest>>>,
    /// Engine thread handle, taken and joined on drop.
    thread: Mutex<Option<JoinHandle<()>>>,
    /// The queries with runs in flight, and the purged ones, whose queued runs never start.
    running: Arc<RunningQuery>,
}

impl SiriusEngine {
    /// Brings up the engine on a dedicated thread (fail-fast) and returns a handle.
    ///
    /// Blocks until the context is initialized — or bring-up fails — so a bad config or GPU
    /// failure surfaces here, before any RPC is served. `config` is the optional Sirius YAML path
    /// (built-in defaults when `None`). With [`EngineTransport::Exchange`] this also waits until
    /// every peer's engine is connected, so the CNs of a world start together.
    pub fn start(config: Option<PathBuf>, transport: EngineTransport) -> Result<Self, String> {
        let (request_tx, request_rx) = channel::<EngineRequest>();
        let (ready_tx, ready_rx) = channel::<Result<(), String>>();
        let running = Arc::new(RunningQuery::default());
        let engine_running = Arc::clone(&running);
        let thread = std::thread::Builder::new()
            .name("sirius-engine".to_string())
            .spawn(move || engine_thread(config, transport, request_rx, ready_tx, engine_running))
            .map_err(|err| format!("failed to spawn sirius-engine thread: {err}"))?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                requests: Mutex::new(Some(request_tx)),
                thread: Mutex::new(Some(thread)),
                running,
            }),
            Ok(Err(err)) => Err(err),
            Err(_) => Err("sirius-engine thread exited during bring-up".to_string()),
        }
    }

    /// Queues one request for the engine thread.
    fn send(&self, request: EngineRequest) -> Result<(), String> {
        self.requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .ok_or_else(|| "sirius-engine is shutting down".to_string())?
            .send(request)
            .map_err(|_| "sirius-engine thread is not running".to_string())
    }
}

/// Engine-thread body: bring up the context, signal readiness, then serve requests until the
/// request channel closes. The context is dropped here, on this thread, when the loop ends.
fn engine_thread(
    config: Option<PathBuf>,
    transport: EngineTransport,
    requests: Receiver<EngineRequest>,
    ready: Sender<Result<(), String>>,
    running: Arc<RunningQuery>,
) {
    let on_exchange = matches!(transport, EngineTransport::Exchange { .. });
    let context = match build_context(config, transport) {
        Ok(context) => {
            // A send error means the caller is already gone; nothing to serve.
            if ready.send(Ok(())).is_err() {
                return;
            }
            context
        }
        Err(err) => {
            let _ = ready.send(Err(err));
            return;
        }
    };
    info!("sirius-engine thread ready");
    // The scope joins the runs still on worker threads before the context drops.
    std::thread::scope(|workers| serve(&context, workers, &requests, &running, on_exchange));
    info!("sirius-engine thread shutting down");
}

/// Serves `requests` until the handle (and its sender) is dropped. `on_exchange` (exchange mode):
/// every fragment is built and started here and waited for on a thread of `workers`, so this
/// thread never waits for admission behind a query group whose next fragment it has yet to
/// build. Otherwise a fragment runs here, one request at a time.
fn serve<'scope, 'ctx: 'scope>(
    context: &'ctx SiriusContext,
    workers: &'scope std::thread::Scope<'scope, '_>,
    requests: &Receiver<EngineRequest>,
    running: &'scope RunningQuery,
    on_exchange: bool,
) {
    while let Ok(request) = requests.recv() {
        match request {
            EngineRequest::Run(mut request) => {
                let edges = request.exchange.take();
                if on_exchange || edges.is_some() {
                    run_on_worker(context, workers, running, request, edges);
                    continue;
                }
                // `execute_substrait` drains the Arrow stream here, on the engine thread,
                // returning owned batches whose buffers are released via their own Arrow C
                // release callbacks, independent of the context. So the batches are safe to
                // send to, and drop on, the caller's thread.
                let result = running
                    .run_as(request.query, || {
                        context
                            .execute_substrait(&request.plan)
                            .map(|batches| Some(FragmentResult::new(batches)))
                            .map_err(|err| err.to_string())
                    })
                    .unwrap_or_else(|| Err(PURGED.to_string()));
                // Ignore a send error: the waiting fragment may have been dropped/cancelled.
                let _ = request.respond.send(result);
            }
            EngineRequest::CancelQuery {
                query,
                reason,
                normal_end,
            } => {
                if let Err(err) = context.cancel_query(query, &reason, normal_end) {
                    warn!(query, error = %err, "failed to cancel a query group");
                }
            }
            EngineRequest::AbortExchangeQuery { query, reason } => {
                if let Err(err) = context.abort_exchange_query(query, &reason) {
                    warn!(query, error = %err, "failed to abort a query on the exchange");
                }
            }
            EngineRequest::EndExchangeQuery { query } => {
                if let Err(err) = context.end_exchange_query(query) {
                    warn!(query, error = %err, "failed to end a query on the exchange");
                }
            }
        }
    }
}

/// What a run of a query purged before it started fails with.
const PURGED: &str = "the fragment's query was purged before it ran";

/// Builds and starts `request`'s fragment on the engine thread and waits for it on a thread of
/// `workers`, which answers the request. Its edges, if any, are all on the exchange, so the run
/// touches nothing of the engine thread's.
fn run_on_worker<'scope, 'ctx: 'scope>(
    context: &'ctx SiriusContext,
    workers: &'scope std::thread::Scope<'scope, '_>,
    running: &'scope RunningQuery,
    request: ExecuteRequest,
    edges: Option<ExchangeEdges>,
) {
    let Some(run) = running.begin(request.query) else {
        let _ = request.respond.send(Err(PURGED.to_string()));
        return;
    };
    // Started here, so the engine has the fragment in its query group before the next request:
    // the start waits neither for admission nor for rows.
    let started = build_fragment(context, &request, edges.as_ref()).and_then(|mut fragment| {
        fragment
            .start()
            .map_err(|err| format!("failed to start fragment: {err}"))?;
        Ok(fragment)
    });
    let fragment = match started {
        Ok(fragment) => fragment,
        Err(err) => {
            let _ = request.respond.send(Err(err));
            return;
        }
    };
    let respond = request.respond.clone();
    let sends = edges.is_some_and(|edges| edges.output.is_some());
    let spawned = std::thread::Builder::new()
        .name("sirius-fragment".to_string())
        .spawn_scoped(workers, move || {
            let _run = run;
            let _ = request.respond.send(wait_started(fragment, sends));
        });
    if let Err(err) = spawned {
        let _ = respond.send(Err(format!("failed to spawn a fragment thread: {err}")));
    }
}

/// Declares `request`'s streams and its `edges` on the exchange, and plans it: all that is left
/// is to run it.
fn build_fragment<'ctx>(
    context: &'ctx SiriusContext,
    request: &ExecuteRequest,
    edges: Option<&ExchangeEdges>,
) -> Result<sirius_ffi::Fragment<'ctx>, String> {
    let mut fragment = context
        .fragment()
        .map_err(|err| format!("failed to create fragment: {err}"))?;
    let Some(edges) = edges else {
        if let Some(schema) = request.stream_inputs.first() {
            return Err(format!(
                "stream {} is not an input on the exchange",
                schema.node_id
            ));
        }
        fragment
            .build(&request.plan)
            .map_err(|err| format!("failed to plan fragment: {err}"))?;
        return Ok(fragment);
    };
    fragment
        .set_exchange_query(edges.query)
        .map_err(|err| format!("failed to set exchange query {}: {err}", edges.query))?;
    if let Some(group) = request.group {
        fragment
            .set_query_group(group.expected_members, group.timeout_ms)
            .map_err(|err| format!("failed to set the query group {}: {err}", edges.query))?;
    }

    for schema in &request.stream_inputs {
        let stream_id = u64::try_from(schema.node_id)
            .map_err(|_| format!("negative exchange node id {}", schema.node_id))?;
        for column in &schema.columns {
            fragment
                .declare_input_column(stream_id, &column.name, &column.ty)
                .map_err(|err| {
                    format!(
                        "failed to declare column {} of stream {stream_id}: {err}",
                        column.name
                    )
                })?;
        }
        let (_, senders) = edges
            .inputs
            .iter()
            .find(|(node_id, _)| *node_id == schema.node_id)
            .ok_or_else(|| format!("stream {stream_id} is not an input on the exchange"))?;
        fragment
            .declare_exchange_input(stream_id, exchange_id_of(schema.node_id)?, *senders)
            .map_err(|err| {
                format!("failed to declare stream {stream_id} as an exchange input: {err}")
            })?;
    }

    if let Some(output) = &edges.output {
        let (mode, keys) = match &output.routing {
            ExchangeRouting::Gather => (sirius_ffi::ExchangeMode::kGather, &[][..]),
            ExchangeRouting::Broadcast => (sirius_ffi::ExchangeMode::kBroadcast, &[][..]),
            ExchangeRouting::Hash(keys) => (sirius_ffi::ExchangeMode::kHash, keys.as_slice()),
        };
        let keys = keys
            .iter()
            .map(|&key| u32::try_from(key).map_err(|_| format!("hash key column {key} overflows")))
            .collect::<Result<Vec<_>, _>>()?;
        fragment
            .declare_exchange_output(
                exchange_id_of(output.node_id)?,
                mode,
                &keys,
                &output.target_workers,
            )
            .map_err(|err| {
                format!(
                    "failed to declare the output to exchange {}: {err}",
                    output.node_id
                )
            })?;
    }

    fragment
        .build(&request.plan)
        .map_err(|err| format!("failed to plan fragment: {err}"))?;
    Ok(fragment)
}

/// Waits for a started fragment and takes its rows unless it `sends` them. It touches nothing of
/// the engine thread's but the fragment, so a worker thread can wait for it.
fn wait_started(
    mut fragment: sirius_ffi::Fragment<'_>,
    sends: bool,
) -> Result<Option<FragmentResult>, String> {
    let completed = fragment
        .wait()
        .map_err(|err| format!("failed to execute fragment: {err}"))?;
    if sends {
        // Cancelled at a normal end of its query: nobody waits for what it had left to send.
        return Ok(None);
    }
    if !completed {
        return Err("the fragment was cancelled when its query ended".to_string());
    }
    // `result_to_arrow` drains the Arrow stream here, returning owned batches that are safe to
    // send to, and drop on, the caller's thread.
    let result = fragment.result_to_arrow().map_err(|err| err.to_string())?;
    Ok(Some(FragmentResult::new(result.batches)))
}

fn exchange_id_of(node_id: i32) -> Result<u32, String> {
    u32::try_from(node_id).map_err(|_| format!("negative exchange node id {node_id}"))
}

/// Brings up a [`SiriusContext`] from an optional config path (built-in defaults when `None`),
/// with what `transport` asks for.
fn build_context(
    config: Option<PathBuf>,
    transport: EngineTransport,
) -> Result<SiriusContext, String> {
    let context = match (transport, config) {
        (EngineTransport::Exchange { peers, worker }, config) => {
            // Returns once every peer is connected, which the last CN to start decides.
            info!(
                worker,
                ?peers,
                "connecting the engine to its exchange peers"
            );
            let context = SiriusContext::with_exchange(config.as_deref(), &peers, worker);
            if context.is_ok() {
                info!(worker, "the engine is connected to every exchange peer");
            }
            context
        }
        (EngineTransport::None, Some(path)) => SiriusContext::from_config_file(&path),
        (EngineTransport::None, None) => SiriusContext::new(),
    }
    .map_err(|err| format!("failed to bring up Sirius engine: {err}"))?;
    info!("Sirius engine context created");
    Ok(context)
}

impl FragmentExecutor for SiriusEngine {
    fn execute(&self, translated: &TranslatedPlan) -> Result<FragmentResult, String> {
        self.run_fragment(FragmentRun {
            plan: translated,
            query: None,
            exchange: None,
            group: None,
        })?
        .ok_or_else(|| "result fragment returned no rows".to_string())
    }

    fn run_fragment(&self, run: FragmentRun<'_>) -> Result<Option<FragmentResult>, String> {
        let (respond, answer) = channel();
        self.send(EngineRequest::Run(ExecuteRequest {
            plan: run.plan.to_substrait_bytes(),
            stream_inputs: run.plan.stream_inputs.clone(),
            query: run.query,
            exchange: run.exchange,
            group: run.group,
            respond,
        }))?;
        answer
            .recv()
            .map_err(|_| "sirius-engine thread dropped the response".to_string())?
    }

    fn refuse_query(&self, query: FragmentInstanceId) {
        self.running.purge(query);
    }

    fn cancel_query(&self, query: u64, reason: &str, normal_end: bool) {
        let reason = reason.to_string();
        let request = EngineRequest::CancelQuery {
            query,
            reason,
            normal_end,
        };
        if let Err(err) = self.send(request) {
            warn!(query, error = %err, "failed to queue a query group's cancel");
        }
    }

    fn abort_exchange_query(&self, query: u64, reason: &str) {
        let reason = reason.to_string();
        if let Err(err) = self.send(EngineRequest::AbortExchangeQuery { query, reason }) {
            warn!(query, error = %err, "failed to queue a query's abort on the exchange");
        }
    }

    fn end_exchange_query(&self, query: u64) {
        if let Err(err) = self.send(EngineRequest::EndExchangeQuery { query }) {
            warn!(query, error = %err, "failed to queue a query's end on the exchange");
        }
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
    use std::time::Instant;

    use arrow_array::{Array, ArrayRef, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;

    use super::*;
    use crate::fragment_executor::ExchangeOutput;

    /// Two engines in one process don't fit the GPU together, so a test that starts one holds
    /// this until its engine is gone.
    static ONE_ENGINE: Mutex<()> = Mutex::new(());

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
        }
    }

    /// Like [`local_files_plan_with_base_schema`] but reads exchange `node_id`'s input stream, as
    /// the translator lowers an `EXCHANGE_NODE`.
    fn stream_read_plan(node_id: i32, columns: &[(&str, bool)]) -> TranslatedPlan {
        use starrocks_plan_translator::StreamInputColumn;
        use substrait::proto::read_rel::{NamedTable, ReadType};
        use substrait::proto::{plan_rel, rel};

        let mut translated = local_files_plan_with_base_schema("", columns);
        let stream_view = sirius_ffi::stream_view_name(node_id as u64);
        let Some(plan_rel::RelType::Root(root)) = &mut translated.plan.relations[0].rel_type else {
            panic!("plan has a root relation");
        };
        let Some(rel::RelType::Read(read)) = root
            .input
            .as_mut()
            .and_then(|input| input.rel_type.as_mut())
        else {
            panic!("root reads a table");
        };
        read.read_type = Some(ReadType::NamedTable(NamedTable {
            names: vec![stream_view.clone()],
            ..Default::default()
        }));
        translated.stream_inputs = vec![StreamInputSchema {
            node_id,
            stream_view,
            columns: columns
                .iter()
                .map(|(name, is_string)| StreamInputColumn {
                    name: name.to_string(),
                    ty: if *is_string { "VARCHAR" } else { "BIGINT" }.to_string(),
                })
                .collect(),
        }];
        translated
    }

    /// End-to-end: drive a `local_files` parquet plan through the engine actor and read the rows
    /// back. Exercises the dedicated-thread bring-up, the channel round-trip, and GPU execution.
    /// Requires a GPU and `LD_LIBRARY_PATH` to the built engine, like the `sirius-ffi` crate's context
    /// test.
    #[test]
    fn engine_executes_local_files_plan() {
        let _one_engine = ONE_ENGINE.lock().unwrap_or_else(|err| err.into_inner());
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

        let engine =
            SiriusEngine::start(None, EngineTransport::None).expect("bring up sirius engine");
        let result = engine.execute(&plan).expect("execute fragment on GPU");
        let total_rows: usize = result.batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 3, "expected 3 rows from the parquet fixture");

        // A purged query's runs never start, and other queries' still run. Checked here rather
        // than in a test of its own: two engines in one process don't fit the GPU together.
        let run = |query| {
            engine.run_fragment(FragmentRun {
                plan: &plan,
                query: Some(query),
                exchange: None,
                group: None,
            })
        };
        let purged = FragmentInstanceId::from_halves(90, 0);
        engine.refuse_query(purged);
        let refused = run(purged).unwrap_err();
        assert!(refused.contains("purged before it ran"), "{refused}");
        let result = run(FragmentInstanceId::from_halves(90, 5))
            .expect("another query still runs")
            .expect("a result fragment returns rows");
        let rows: usize = result.batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, 3);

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

    /// Before fragments ran on worker threads the receiver held the engine thread while it
    /// waited, so its sender, queued behind it, never ran.
    #[test]
    fn a_receiver_gets_its_rows_from_a_sender_submitted_after_it_on_the_same_engine() {
        let _one_engine = ONE_ENGINE.lock().unwrap_or_else(|err| err.into_inner());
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
        // One query at a time, the engine's default: the receiver and its sender are one query
        // group, which holds one admission permit, so the sender runs while the receiver waits
        // for it. Small spaces, so the engine fits beside whatever else uses the GPU.
        let config = dir.path().join("engine.yaml");
        let yaml = "sirius:
  topology:
    num_gpus: 1
  space:
    gpu:
      - device_id: 0
        memory_capacity: 2147483648
    host:
      - numa_id: 0
        memory_capacity: 4294967296
";
        std::fs::write(&config, yaml).unwrap();
        let port = (28000..30000)
            .find(|port| std::net::TcpListener::bind(("127.0.0.1", *port)).is_ok())
            .expect("a free port below 30000");
        let world_of_one = EngineTransport::Exchange {
            peers: vec![format!("127.0.0.1:{port}")],
            worker: 0,
        };
        let engine =
            SiriusEngine::start(Some(config), world_of_one).expect("bring up sirius engine");

        const QUERY: u64 = 77;
        let submit = |plan: &TranslatedPlan, inputs, output| {
            let (respond, answer) = channel();
            engine
                .send(EngineRequest::Run(ExecuteRequest {
                    plan: plan.to_substrait_bytes(),
                    stream_inputs: plan.stream_inputs.clone(),
                    query: Some(FragmentInstanceId::from_halves(QUERY as i64, 0)),
                    exchange: Some(ExchangeEdges {
                        query: QUERY,
                        inputs,
                        output,
                    }),
                    group: Some(QueryGroup {
                        expected_members: 2,
                        timeout_ms: 60_000,
                    }),
                    respond,
                }))
                .expect("queue the fragment");
            answer
        };
        let columns = [("id", false), ("name", true)];
        let receiver = submit(&stream_read_plan(4, &columns), vec![(4, 1)], None);
        let sender = submit(
            &local_files_plan_with_base_schema(path.to_str().unwrap(), &columns),
            Vec::new(),
            Some(ExchangeOutput {
                node_id: 4,
                routing: ExchangeRouting::Gather,
                target_workers: vec![0],
            }),
        );

        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let answer_of = |answer: Receiver<Result<Option<FragmentResult>, String>>, who| {
            let left = deadline.saturating_duration_since(Instant::now());
            answer.recv_timeout(left).unwrap_or_else(|_| {
                // So the engine's teardown does not wait for the run for good.
                engine.abort_exchange_query(QUERY, "the test gave up");
                panic!("the {who} did not return within 30 s");
            })
        };
        let sent = answer_of(sender, "sender").expect("run the sender");
        assert!(sent.is_none(), "a sender fragment returns no rows");
        let received = answer_of(receiver, "receiver")
            .expect("run the receiver")
            .expect("the receiver returns rows");
        let mut ids: Vec<i64> = received
            .batches
            .iter()
            .flat_map(|batch| {
                let ids = batch.column(0).as_any().downcast_ref::<Int64Array>();
                ids.expect("the first column is the ids").values().to_vec()
            })
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, [1, 2, 3]);
        engine.end_exchange_query(QUERY);

        // A fragment with no edge on the exchange still runs here, on the engine thread.
        let scan = local_files_plan_with_base_schema(path.to_str().unwrap(), &columns);
        let scanned = engine.execute(&scan).expect("run a fragment with no edge");
        let rows: usize = scanned.batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, 3);
    }
}
