use std::{num::NonZeroU32, path::PathBuf, sync::Arc, time::Duration};

use anyhow::{Result, anyhow};
use backon::{ExponentialBuilder, Retryable};
use clap::Parser;
use sirius_starrocks_cn::LakeGroup;
#[cfg(not(feature = "sirius-engine"))]
use sirius_starrocks_cn::StubExecutor;
use sirius_starrocks_cn::{
    BackendServer, BrpcServer, ComputeNodeConfig, EngineCapability, FeConfig, FragmentExecutor,
    HeartbeatServer, LakeHost, ReceiptDirectory, ReceiptSource, SharedHeartbeatState,
    register_node, report_to_frontend_once, start_backend_server, start_heartbeat_server,
};
#[cfg(feature = "sirius-engine")]
use sirius_starrocks_cn::{
    ControllerLimits, EngineSteps, NoReceipts, QueryController, SiriusEngine, SystemClock,
};
use starrocks_plan_translator::HostConfig;
use tokio::task::{JoinError, JoinSet};
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, instrument, warn};
use tracing_subscriber::fmt::format::FmtSpan;

// Initial delay for the startup registration backoff; doubles up to the cap on each retry.
const REGISTRATION_RETRY_INTERVAL: Duration = Duration::from_secs(1);
// Upper bound on the exponential backoff delay so a large attempt count stays bounded.
const REGISTRATION_MAX_RETRY_INTERVAL: Duration = Duration::from_secs(30);
const REGISTRATION_REFRESH_INTERVAL: Duration = Duration::from_secs(10);
const HEARTBEAT_STALE_AFTER: Duration = Duration::from_secs(30);
// StarRocks BEs/CNs regularly report inventory; this skeleton reports empty state.
const FRONTEND_REPORT_INTERVAL: Duration = Duration::from_secs(10);

#[derive(Debug, Parser)]
struct Args {
    /// StarRocks FE connection settings.
    #[command(flatten, next_help_heading = "FE")]
    fe: FeConfig,

    /// Rust CN listener and advertised metadata settings.
    #[command(flatten, next_help_heading = "CN")]
    compute_node: ComputeNodeConfig,

    /// FE registration retry settings.
    #[command(flatten, next_help_heading = "Registration")]
    registration: RegistrationConfig,

    /// Sirius engine bring-up settings.
    #[command(flatten, next_help_heading = "Engine")]
    engine: EngineConfig,
}

#[derive(Clone, Debug, clap::Args)]
struct RegistrationConfig {
    /// Maximum FE registration attempts before startup fails.
    #[arg(long, default_value_t = NonZeroU32::new(120).expect("nonzero literal"))]
    registration_max_attempts: NonZeroU32,
}

#[derive(Clone, Debug, clap::Args)]
/// Sirius engine bring-up settings.
struct EngineConfig {
    /// Path to a Sirius YAML config file. When unset, built-in engine defaults are used.
    #[arg(long)]
    sirius_config: Option<PathBuf>,
    /// Submit plans with declared lake scans to the engine. Off by default; the engine's own
    /// setting `lake_scan.enabled` has to be on as well.
    #[arg(long)]
    lake_scan: bool,
    /// An `s3://` prefix declared lake scans may read under. Repeat it for several. Without
    /// one every scan of a lake table is refused.
    #[arg(long = "lake-authorized-prefix", value_name = "PREFIX")]
    lake_authorized_prefixes: Vec<String>,
    /// The epoch of the attempts this compute node works on. With the query id of a request
    /// it names the receipt of the attempt.
    #[arg(long, default_value_t = 1)]
    lake_epoch: u64,
    /// A directory with the receipt manifest of each attempt, named
    /// `<query id>-<epoch>.json`. Without it no attempt has a receipt, and every scan of a
    /// lake table is refused.
    #[arg(long, value_name = "DIRECTORY")]
    lake_receipt_dir: Option<PathBuf>,
    /// The address the receipts name this compute node by: its brpc address as the frontend
    /// knows it. With it, and with declared lake scans on, an attempt whose receipt has two
    /// fragment instances on this compute node is run; without it only an attempt with one
    /// instance is.
    #[arg(long, value_name = "IP:PORT")]
    lake_self_address: Option<std::net::SocketAddr>,
}

impl EngineConfig {
    /// What the host designates for scans of lake tables.
    fn lake_host(&self) -> LakeHost {
        LakeHost {
            config: HostConfig {
                authorized_prefixes: self.lake_authorized_prefixes.clone(),
            },
            epoch: self.lake_epoch,
            receipts: self.lake_receipt_dir.as_ref().map(|directory| {
                Arc::new(ReceiptDirectory::new(directory)) as Arc<dyn ReceiptSource>
            }),
        }
    }
}

impl Args {
    /// Starts the CN listeners, registers with FE, and waits for shutdown.
    #[instrument(name = "compute_node", skip_all)]
    async fn run(self) -> Result<()> {
        // Build the fragment executor before serving any RPC. Compiled with the engine, this brings
        // up the GPU engine on its dedicated thread (fail-fast: a bad config or GPU failure exits
        // before FE can route work here); otherwise it is a stub. The handle is held for the
        // process lifetime and torn down after the servers stop, below.
        #[cfg(feature = "sirius-engine")]
        let (executor, capability, group) = {
            let engine = Arc::new(
                SiriusEngine::start(self.engine.sirius_config.clone())
                    .map_err(|err| anyhow!(err))?,
            );
            // The controller of the attempts with two instances here drives the engine's
            // fragments step by step.
            let group = match (self.engine.lake_scan, self.engine.lake_self_address) {
                (true, Some(address)) => {
                    let host = self.engine.lake_host();
                    let receipts = host
                        .receipts
                        .clone()
                        .unwrap_or_else(|| Arc::new(NoReceipts) as Arc<dyn ReceiptSource>);
                    Some(LakeGroup::new(
                        QueryController::new(
                            EngineSteps::new(engine.clone()),
                            SystemClock,
                            receipts,
                            ControllerLimits::default(),
                            address,
                        )
                        .with_host(host.config, host.epoch),
                    ))
                }
                _ => None,
            };
            let executor: Arc<dyn FragmentExecutor> = engine.clone();
            let capability: Option<Arc<dyn EngineCapability>> = Some(engine);
            (executor, capability, group)
        };
        #[cfg(not(feature = "sirius-engine"))]
        let (executor, capability, group) = {
            warn_engine_disabled(&self.engine);
            let executor: Arc<dyn FragmentExecutor> = Arc::new(StubExecutor);
            let capability: Option<Arc<dyn EngineCapability>> = None;
            (executor, capability, None::<LakeGroup>)
        };

        let state = SharedHeartbeatState::new();

        // HeartbeatService tells FE this process is alive and captures FE identity. The configured
        // FE host pins the report target so a hostile heartbeat cannot redirect outbound reports.
        let heartbeat_server = start_heartbeat_server(
            self.compute_node.clone(),
            state.clone(),
            Some(self.fe.host.clone()),
        )?;
        // BackendService exposes the shallow CN RPC skeleton on the normal thrift port.
        let backend_server = start_backend_server(&self.compute_node)?;
        // BRPC PInternalService dispatches plan fragments on the brpc port.
        let brpc_runtime = BrpcRuntime::start(
            &self.compute_node,
            executor.clone(),
            capability,
            self.engine.lake_scan,
            self.engine.lake_host(),
            group,
        )?;
        self.registration
            .register_node_with_retries(&self.fe, &self.compute_node)
            .await?;

        // Reports start after heartbeat records FE thrift address and backend id.
        let report_task = tokio::spawn(maintain_frontend_report(
            self.compute_node.clone(),
            state.clone(),
        ));
        let registration_task =
            tokio::spawn(RegistrationMonitor::new(self.fe, self.compute_node, state).run());

        info!("compute node registered; waiting for FE heartbeats");
        let result = RunningComputeNode {
            heartbeat_server,
            backend_server,
            brpc_runtime,
            registration_task,
            report_task,
        }
        .wait_until_shutdown()
        .await;

        // The servers have stopped by the time `wait_until_shutdown` returns, so no in-flight RPC
        // can touch the engine. Drop the executor last for an ordered teardown — the engine closes
        // its thread and tears down the context (joined) here.
        #[cfg(feature = "sirius-engine")]
        info!("tearing down Sirius engine");
        drop(executor);
        result
    }
}

/// Warns when an engine config is supplied but the engine was compiled out, so the flag is
/// silently ignored rather than honored.
#[cfg(not(feature = "sirius-engine"))]
fn warn_engine_disabled(engine: &EngineConfig) {
    if engine.sirius_config.is_some() {
        warn!("--sirius-config ignored: built without the `sirius-engine` feature");
    }
}

impl RegistrationConfig {
    /// Registers the compute node with FE, retrying with exponential backoff during FE startup
    /// or transient failures up to the configured maximum number of attempts.
    #[instrument(skip_all, fields(max_attempts = self.registration_max_attempts.get()))]
    async fn register_node_with_retries(
        &self,
        fe: &FeConfig,
        compute_node: &ComputeNodeConfig,
    ) -> Result<()> {
        let max_attempts = self.registration_max_attempts.get();
        // `with_max_times` counts retries after the first attempt, so total tries == max_attempts.
        let backoff = ExponentialBuilder::default()
            .with_min_delay(REGISTRATION_RETRY_INTERVAL)
            .with_max_delay(REGISTRATION_MAX_RETRY_INTERVAL)
            .with_max_times(max_attempts as usize - 1);

        (|| register_node(fe, compute_node))
            .retry(backoff)
            .notify(|err, delay| {
                warn!(
                    error = %err,
                    retry_after_secs = delay.as_secs(),
                    "failed to register compute node with FE; retrying"
                );
            })
            .await
            .map_err(|err| {
                anyhow!(
                    "failed to register compute node with FE after {max_attempts} attempts: {err}"
                )
            })
    }
}

/// Periodic FE registration refresher used when heartbeats become stale.
struct RegistrationMonitor {
    /// StarRocks FE connection settings.
    fe: FeConfig,
    /// Rust CN metadata expected to be present in FE.
    compute_node: ComputeNodeConfig,
    /// Shared heartbeat state used to detect missing or stale heartbeats.
    state: SharedHeartbeatState,
}

impl RegistrationMonitor {
    /// Builds the background registration monitor.
    fn new(fe: FeConfig, compute_node: ComputeNodeConfig, state: SharedHeartbeatState) -> Self {
        Self {
            fe,
            compute_node,
            state,
        }
    }

    /// Runs the monitor until the task is aborted during process shutdown.
    async fn run(self) {
        loop {
            tokio::time::sleep(REGISTRATION_REFRESH_INTERVAL).await;

            if let Some(elapsed) = self.state.last_heartbeat_elapsed()
                && elapsed < HEARTBEAT_STALE_AFTER
            {
                continue;
            }

            debug!(
                stale_after_secs = HEARTBEAT_STALE_AFTER.as_secs(),
                "heartbeat is stale or missing; ensuring compute node registration"
            );
            if let Err(err) = register_node(&self.fe, &self.compute_node).await {
                warn!(
                    error = %err,
                    retry_after_secs = REGISTRATION_REFRESH_INTERVAL.as_secs(),
                    "failed to refresh compute node registration with FE"
                );
            }
        }
    }
}

/// Periodically sends the FE a truthful empty inventory report after heartbeat identity exists.
async fn maintain_frontend_report(compute_node: ComputeNodeConfig, state: SharedHeartbeatState) {
    loop {
        tokio::time::sleep(FRONTEND_REPORT_INTERVAL).await;

        // Thrift clients are blocking, so run the single report call off the async runtime.
        let compute_node = compute_node.clone();
        let state = state.clone();
        match tokio::task::spawn_blocking(move || report_to_frontend_once(&compute_node, &state))
            .await
        {
            // FE accepted the empty inventory report.
            Ok(Ok(Some(_result))) => {
                debug!("reported compute node inventory to FE");
            }
            // Heartbeat has not yet supplied both FE address and backend id.
            Ok(Ok(None)) => {
                debug!("skipping FE report until heartbeat provides FE address and backend id");
            }
            // Network or FE thrift failures are retried by the next loop iteration.
            Ok(Err(err)) => {
                warn!(
                    error = %err,
                    retry_after_secs = FRONTEND_REPORT_INTERVAL.as_secs(),
                    "failed to report compute node inventory to FE"
                );
            }
            // A panic or cancellation in the blocking worker should not stop the CN process.
            Err(err) => {
                warn!(
                    error = %err,
                    retry_after_secs = FRONTEND_REPORT_INTERVAL.as_secs(),
                    "FE report worker failed"
                );
            }
        }
    }
}

/// Dedicated current-thread Tokio runtime used for the BRPC service future.
struct BrpcRuntime {
    /// Cancellation token passed into `BrpcServer::serve_with_listener_shutdown`.
    shutdown: CancellationToken,
    /// Blocking task that owns the current-thread runtime and BRPC listener.
    join: tokio::task::JoinHandle<Result<()>>,
}

impl BrpcRuntime {
    /// Binds the BRPC listener and starts serving it on a dedicated runtime, dispatching fragments
    /// to `executor`.
    fn start(
        compute_node: &ComputeNodeConfig,
        executor: Arc<dyn FragmentExecutor>,
        capability: Option<Arc<dyn EngineCapability>>,
        lake_scan: bool,
        lake_host: LakeHost,
        group: Option<LakeGroup>,
    ) -> Result<Self> {
        let listener = BrpcServer::bind(compute_node.bind_host.as_str(), compute_node.brpc_port)?;
        let shutdown = CancellationToken::new();
        let server_shutdown = shutdown.clone();
        // The waits and the retention of the controller are looked at once a second, until
        // the server is told to stop.
        if let Some(group) = group.clone() {
            let stop = shutdown.clone();
            std::thread::Builder::new()
                .name("lake-controller-tick".to_string())
                .spawn(move || {
                    while !stop.is_cancelled() {
                        std::thread::sleep(Duration::from_secs(1));
                        group.tick();
                    }
                })
                .map_err(|err| anyhow!("failed to start the controller's timer: {err}"))?;
        }
        let join = tokio::task::spawn_blocking(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_io()
                .build()
                .map_err(|err| anyhow!("failed to create BRPC service runtime: {err}"))?;
            let server = match (capability, group) {
                (Some(capability), Some(group)) => {
                    BrpcServer::with_group(executor, capability, lake_scan, lake_host, group)
                }
                (Some(capability), None) => {
                    BrpcServer::with_engine(executor, capability, lake_scan, lake_host)
                }
                (None, _) => BrpcServer::with_executor(executor),
            };
            runtime.block_on(
                server.serve_with_listener_shutdown(listener, server_shutdown.cancelled_owned()),
            )
        });

        Ok(Self { shutdown, join })
    }
}

/// Active CN listener handles plus the background maintenance tasks.
struct RunningComputeNode {
    /// Blocking thrift heartbeat server handle.
    heartbeat_server: HeartbeatServer,
    /// Blocking thrift backend service server handle.
    backend_server: BackendServer,
    /// BRPC runtime task and shutdown token.
    brpc_runtime: BrpcRuntime,
    /// Background task that refreshes FE registration when heartbeats are stale.
    registration_task: tokio::task::JoinHandle<()>,
    /// Background task that reports empty CN inventory to FE.
    report_task: tokio::task::JoinHandle<()>,
}

impl RunningComputeNode {
    /// Waits until a signal, a server exit, or a background-task exit requires shutdown, then
    /// stops every component and drains the servers.
    async fn wait_until_shutdown(self) -> Result<()> {
        let heartbeat_shutdown = self.heartbeat_server.shutdown_handle();
        let backend_shutdown = self.backend_server.shutdown_handle();
        let brpc_shutdown = self.brpc_runtime.shutdown.clone();

        // Drive every server's join as a labelled task so the first exit can be observed in the
        // select and the rest drained with one loop, instead of repeating the join logic per arm.
        let mut servers: JoinSet<(&'static str, Result<()>)> = JoinSet::new();
        let heartbeat_server = self.heartbeat_server;
        servers.spawn_blocking(move || ("heartbeat", heartbeat_server.join()));
        let backend_server = self.backend_server;
        servers.spawn_blocking(move || ("backend", backend_server.join()));
        let brpc_join = self.brpc_runtime.join;
        servers.spawn(async move {
            let result = brpc_join
                .await
                .unwrap_or_else(|err| Err(anyhow!("BRPC service task failed: {err}")));
            ("BRPC", result)
        });

        let mut registration_task = self.registration_task;
        let mut report_task = self.report_task;
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .map_err(|err| anyhow!("failed to install SIGTERM handler: {err}"))?;

        // Identify the first shutdown trigger and the result to report.
        let outcome = tokio::select! {
            signal = tokio::signal::ctrl_c() => {
                signal.map_err(|err| anyhow!("failed to wait for ctrl-c: {err}"))?;
                info!(signal = "ctrl-c", "shutdown signal received");
                Ok(())
            }
            _ = terminate.recv() => {
                info!(signal = "sigterm", "shutdown signal received");
                Ok(())
            }
            Some(joined) = servers.join_next() => server_result(joined),
            result = &mut registration_task => {
                result.map_err(|err| anyhow!("registration monitor task failed: {err}"))?;
                Err(anyhow!("registration monitor exited unexpectedly"))
            }
            result = &mut report_task => {
                result.map_err(|err| anyhow!("FE report task failed: {err}"))?;
                Err(anyhow!("FE report task exited unexpectedly"))
            }
        };

        // Stop the background tasks and every server (all idempotent), then drain the servers
        // that have not exited yet, keeping the first failure as the reported error.
        registration_task.abort();
        report_task.abort();
        heartbeat_shutdown.shutdown();
        backend_shutdown.shutdown();
        brpc_shutdown.cancel();

        let mut result = outcome;
        while let Some(joined) = servers.join_next().await {
            if let Err(err) = server_result(joined)
                && result.is_ok()
            {
                result = Err(err);
            }
        }
        if result.is_ok() {
            info!("shutdown complete");
        }
        result
    }
}

/// Flattens a server join task's outcome into a single result, logging a server-side error.
fn server_result(joined: Result<(&'static str, Result<()>), JoinError>) -> Result<()> {
    match joined {
        Ok((server, result)) => {
            if let Err(err) = &result {
                error!(error = %err, server, "server exited");
            }
            result
        }
        Err(err) => Err(anyhow!("server join task failed: {err}")),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "sirius_starrocks_cn=info,info".into()),
        )
        // Emit span close events so instrumented spans report their busy/idle timings.
        .with_span_events(FmtSpan::CLOSE)
        .init();

    Args::parse().run().await
}
