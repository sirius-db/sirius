//! Bindings to the existing Sirius C++ FFI for execution and object stores.
//!
//! This API remains supported while the public C API gains execution support.
//! It requires a C++20 compiler and a matching Sirius C++ toolchain.
//! Use `sirius` for the public C ABI configuration API.

// Retain this dependency so its native library link directives reach consumers.
use sirius_sys as _;

/// Low-level C++ bridge, including object-store configuration.
pub mod bridge;
mod shared;
pub use bridge::{
    ActivateState, BuildState, Context, ExecutionStatus, ObjectStoreConfig, ObjectStoreConfigArgs,
    SigningMode, Transport, WaitOrigin, drop_object_store_prefix, make_context,
    make_context_from_config, make_context_from_config_with_object_store, make_object_store_config,
    object_store_config_for_uri,
};
pub use shared::{AttemptKey, ExecutionControl, SharedAttempt};

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use arrow_array::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow_array::{RecordBatch, RecordBatchReader};
use arrow_schema::SchemaRef;
use cxx::{Exception, UniquePtr, let_cxx_string};

/// The C++ context of one engine.
struct ContextPtr(UniquePtr<bridge::Context>);

// SAFETY: Context has no thread affinity. The mutex protects access to the Context pointer
// and its primary connection. Fragments access the shared runtime via their own connections.
unsafe impl Send for ContextPtr {}

struct FragmentPtr(UniquePtr<bridge::Fragment>);

// SAFETY: C++ permits ownership transfer between threads. Only one Rust owner can access the
// fragment, and C++ rejects operations on a connection lent to its worker until the join.
unsafe impl Send for FragmentPtr {}

/// Stop signal for one accepted execution. May outlive the fragment and engine.
/// Dropping the signal does not stop the execution.
pub struct Cancellation(UniquePtr<bridge::Cancellation>);

// SAFETY: the C++ handle owns only a thread-safe stop source. Its lifetime is independent
// of the fragment, and cancel() may race another cancel(), wait(), or fragment destruction.
unsafe impl Send for Cancellation {}
unsafe impl Sync for Cancellation {}

impl Cancellation {
    /// Request cancellation. Call [`Fragment::wait`] on the owner to observe the final outcome.
    pub fn cancel(&self) {
        self.0.cancel();
    }
}

struct FactoryPtr(UniquePtr<bridge::FragmentFactory>);
// SAFETY: the factory borrows only the immutable C++ runtime and database, both owned
// by this Engine. It never enters the primary connection. New connections are private.
unsafe impl Send for FactoryPtr {}
unsafe impl Sync for FactoryPtr {}

/// The mutex protects the raw context and its primary connection.
/// Fragment execution, cancellation and retirement do not require either lock.
struct Engine {
    factory: FactoryPtr,
    context: Mutex<ContextPtr>,
}

impl Engine {
    fn shared(context: UniquePtr<bridge::Context>) -> Result<Arc<Self>, Exception> {
        // SAFETY: factory drops before context. Every derived owner retains this Arc.
        let factory = unsafe { context.fragment_factory()? };
        Ok(Arc::new(Self {
            factory: FactoryPtr(factory),
            context: Mutex::new(ContextPtr(context)),
        }))
    }

    /// Enter the engine. A poisoned lock is entered anyway: it guards a pointer, and a panic
    /// in Rust leaves no C++ invariant broken.
    fn lock(&self) -> MutexGuard<'_, ContextPtr> {
        self.context.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// An initialized Sirius engine context.
///
/// Constructing one brings up the engine (GPU resources included). The engine is torn down
/// when the context, its [`SharedAttempt`] owners and its [`Fragment`]s have been dropped.
///
/// Bring-up is fallible: GPU initialization or parsing a config file can fail,
/// surfaced here as a [`cxx::Exception`].
///
/// The engine keeps process-global GPU state, so it currently supports a single
/// live context per process; constructing or holding more than one concurrently
/// is unsupported and is not prevented by a runtime check. An attempt or fragment that
/// outlives its context counts as a live context.
///
/// A context can be shared between threads. Independent builds serialize with each other and
/// direct Substrait execution. Separate fragments may execute concurrently under admission.
pub struct SiriusContext {
    engine: Arc<Engine>,
}

/// Fully materialized output of one Substrait execution.
pub struct SubstraitResult {
    /// Arrow schema reported by the result stream, also available for empty results.
    pub schema: SchemaRef,
    /// Eagerly collected output batches.
    pub batches: Vec<RecordBatch>,
}

impl SiriusContext {
    /// Bring up a new, initialized Sirius engine context configured from
    /// built-in defaults.
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            engine: Engine::shared(bridge::make_context()?)?,
        })
    }

    /// Bring up a new, initialized Sirius engine context configured from the
    /// YAML config file at `path`.
    pub fn from_config_file(path: &Path) -> Result<Self, Exception> {
        // cxx passes the path to the C++ `const std::string&` parameter; build
        // one from the (lossy) UTF-8 form of the platform path.
        let_cxx_string!(config_path = path.to_string_lossy().as_ref());
        Ok(Self {
            engine: Engine::shared(bridge::make_context_from_config(&config_path)?)?,
        })
    }

    /// Execute a serialized Substrait plan on the GPU and return the result rows.
    ///
    /// `plan` is the protobuf-encoded `substrait::Plan`; its reads must be
    /// resolvable by the embedded DuckDB used for lowering (e.g. `local_files`
    /// parquet reads), and every operator must be one the GPU engine supports —
    /// there is no CPU fallback here, so an unsupported plan returns an error.
    ///
    /// The result is collected eagerly into owned [`RecordBatch`]es. DuckDB's
    /// Arrow stream converts each batch using this context's client state, so the
    /// stream is drained while the context is alive; the returned batches own
    /// their buffers and are independent of the context's lifetime.
    pub fn execute_substrait(&mut self, plan: &[u8]) -> Result<Vec<RecordBatch>, SiriusError> {
        Ok(self.execute_substrait_result(plan)?.batches)
    }

    /// Execute a serialized Substrait plan and retain its Arrow schema for empty results.
    pub fn execute_substrait_result(
        &mut self,
        plan: &[u8],
    ) -> Result<SubstraitResult, SiriusError> {
        // The engine writes a self-owning Arrow C Data Interface stream into
        // `stream`; the FFI takes its address as an integer (a `uintptr_t`).
        let mut stream = FFI_ArrowArrayStream::empty();
        let out_stream_addr = std::ptr::addr_of_mut!(stream) as usize;
        let_cxx_string!(plan = plan);
        let mut context = self.engine.lock();
        // SAFETY: `out_stream_addr` is the address of `stream`, a live, writable
        // `FFI_ArrowArrayStream` owned by this stack frame for the call's duration.
        unsafe {
            context
                .0
                .pin_mut()
                .execute_substrait(&plan, out_stream_addr)
                .map_err(SiriusError::Engine)?;
        }
        // Drained under the engine's lock: the conversion dereferences the context.
        collect_arrow_stream(stream)
    }

    /// Create a [`Fragment`] on this context's engine.
    pub fn fragment(&self) -> Result<Fragment, SiriusError> {
        let mut context = self.engine.lock();
        // SAFETY: the fragment below holds a share of the engine, so the C++ context outlives
        // the C++ fragment.
        let inner =
            unsafe { bridge::make_fragment(context.0.pin_mut()) }.map_err(SiriusError::Engine)?;
        drop(context);
        Ok(Fragment {
            inner: FragmentPtr(inner),
            engine: Arc::clone(&self.engine),
        })
    }
}

/// Drain while the owner of the associated connection is alive.
fn collect_arrow_stream(stream: FFI_ArrowArrayStream) -> Result<SubstraitResult, SiriusError> {
    let reader = RecordBatchStreamReader::try_new(stream).map_err(SiriusError::Arrow)?;
    let schema = reader.schema();
    let batches = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(SiriusError::Arrow)?;
    Ok(SubstraitResult { schema, batches })
}

/// Name of the view a plan reads to consume input stream `stream_id`: [`Fragment::build`]
/// creates it, and the plan names it where a file scan would otherwise appear.
pub fn stream_view_name(stream_id: u64) -> String {
    bridge::stream_view_name(stream_id)
        .to_string_lossy()
        .into_owned()
}

/// One plan fragment of a multi-fragment query, running on the engine of the
/// [`SiriusContext`] it was made from.
///
/// A fragment is either intermediate (it declares output streams) or a result fragment (no
/// output stream; it produces Arrow). Both kinds may declare input streams that other
/// fragments feed. Usage order: declare inputs and outputs, [`build`](Self::build),
/// [`relay_from`](Self::relay_from) every sender, [`run`](Self::run), then drain through
/// another fragment's `relay_from` or through [`result_to_arrow`](Self::result_to_arrow).
/// `sirius::ffi::Fragment` in `include/sirius/ffi.hpp` holds the contract of each call; a
/// C++ exception is returned as an error.
///
/// A fragment keeps its engine alive, so it may outlive its [`SiriusContext`], and it can be
/// moved to another thread. Use [`start`](Self::start) and [`wait`](Self::wait) in place of
/// [`run`](Self::run) for asynchronous execution. Dropping an unwaited fragment requests only
/// its own cancellation and joins the worker before releasing the connection.
///
/// Fragments created by [`SharedAttempt::fragment`] use [`Self::prepare_shared`] and
/// [`Self::submit_parked`]. Obtain an [`ExecutionControl`] before submission. The unique
/// owner must still wait once or drop the fragment.
pub struct Fragment {
    // Rust drops fields in declaration order. Join and destroy C++ before releasing the engine.
    inner: FragmentPtr,
    engine: Arc<Engine>,
}

impl Fragment {
    /// Declare one column of input stream `stream_id`, in plan order. `ty` is a DuckDB type
    /// name (`BIGINT`, `DECIMAL(15,2)`, `DATE`, …). Fails after `build`.
    pub fn declare_input_column(
        &mut self,
        stream_id: u64,
        name: &str,
        ty: &str,
    ) -> Result<(), SiriusError> {
        let_cxx_string!(name = name);
        let_cxx_string!(ty = ty);
        self.inner
            .0
            .pin_mut()
            .declare_input_column(stream_id, &name, &ty)
            .map_err(SiriusError::Engine)
    }

    /// Declare a sender that must close input stream `stream_id` before it ends. With none
    /// declared the stream expects the single sender 0. Fails after `build`.
    pub fn declare_input_sender(
        &mut self,
        stream_id: u64,
        sender_id: u32,
    ) -> Result<(), SiriusError> {
        self.inner
            .0
            .pin_mut()
            .declare_input_sender(stream_id, sender_id)
            .map_err(SiriusError::Engine)
    }

    /// Declare the row count of input stream `stream_id`, summed over its senders, so the
    /// optimizer can pick a join's build side. Fails after `build`.
    pub fn declare_input_cardinality(
        &mut self,
        stream_id: u64,
        rows: u64,
    ) -> Result<(), SiriusError> {
        self.inner
            .0
            .pin_mut()
            .declare_input_cardinality(stream_id, rows)
            .map_err(SiriusError::Engine)
    }

    /// Declare an output stream. A fragment with no output stream is a result fragment; two
    /// or more need a partitioning. Fails after `build` or on a duplicate id.
    pub fn declare_output(&mut self, stream_id: u64) -> Result<(), SiriusError> {
        self.inner
            .0
            .pin_mut()
            .declare_output(stream_id)
            .map_err(SiriusError::Engine)
    }

    /// Every declared output receives the full fragment output.
    pub fn declare_output_broadcast(&mut self) -> Result<(), SiriusError> {
        self.inner
            .0
            .pin_mut()
            .declare_output_broadcast()
            .map_err(SiriusError::Engine)
    }

    /// Declare one hash-partition key column of a multi-output fragment. Call once per key,
    /// in partition-expression order.
    pub fn declare_output_hash_key(&mut self, column_index: u32) -> Result<(), SiriusError> {
        self.inner
            .0
            .pin_mut()
            .declare_output_hash_key(column_index)
            .map_err(SiriusError::Engine)
    }

    /// Lower and plan the protobuf-encoded `substrait::Plan` against the declared streams. A
    /// failed build leaves the fragment unbuilt, so it may be called again.
    pub fn build(&mut self, substrait_plan: &[u8]) -> Result<(), SiriusError> {
        let_cxx_string!(plan = substrait_plan);
        self.inner
            .0
            .pin_mut()
            .build(&plan)
            .map_err(SiriusError::Engine)
    }

    /// Move every batch parked on `source`'s output stream `source_stream_id` into this
    /// fragment's input stream `input_stream_id`, then close `sender_id` on it. Call it after
    /// a successful source `run` or `wait` and before this fragment starts. Returns the number moved.
    ///
    /// A source made from another context is refused with [`SiriusError::InvalidInput`]
    /// before the engine is entered. Within the same context both fragments must be
    /// independent or belong to the same shared attempt. A mismatched attempt returns
    /// [`SiriusError::Engine`] before moving batches or closing the sender.
    ///
    /// The engine checks the fragments and the streams before it moves a batch, but not whether
    /// this fragment's input has already ended. An ended input refuses the batch after it has
    /// left `source`: the call returns an error and that batch is not returned to the source.
    ///
    /// A relay is not rolled back on error. Batches already accepted by this input stay there,
    /// and retrying does not rewind the source. The source has still run and this fragment is
    /// still built; an error does not guarantee that the sender was closed.
    pub fn relay_from(
        &mut self,
        source: &mut Fragment,
        source_stream_id: u64,
        input_stream_id: u64,
        sender_id: u32,
    ) -> Result<usize, SiriusError> {
        if !Arc::ptr_eq(&self.engine, &source.engine) {
            return Err(SiriusError::InvalidInput(
                "relay_from: the source fragment belongs to another context".to_owned(),
            ));
        }
        self.inner
            .0
            .pin_mut()
            .relay_from(
                source.inner.0.pin_mut(),
                source_stream_id,
                input_stream_id,
                sender_id,
            )
            .map_err(SiriusError::Engine)
    }

    /// Close sender `sender_id` on input stream `stream_id`: the end-of-stream of a sender
    /// that is not relayed from a local fragment.
    pub fn close_input(&mut self, stream_id: u64, sender_id: u32) -> Result<(), SiriusError> {
        self.inner
            .0
            .pin_mut()
            .close_input(stream_id, sender_id)
            .map_err(SiriusError::Engine)
    }

    /// Execute the fragment and block until its pipelines finish. Every input must be closed
    /// first. Runs once; after a failure, build a new fragment.
    pub fn run(&mut self) -> Result<(), SiriusError> {
        self.inner.0.pin_mut().run().map_err(SiriusError::Engine)
    }

    /// Submit a built fragment with closed inputs without waiting for a query slot.
    /// A [`SiriusError::Submission`] means no worker was accepted. The handle can be shared
    /// immediately with another thread. Only `wait` or drop may follow a successful start.
    pub fn start(&mut self) -> Result<Cancellation, SiriusError> {
        self.inner
            .0
            .pin_mut()
            .start()
            .map(Cancellation)
            .map_err(SiriusError::Submission)
    }

    /// Join one accepted worker through transaction cleanup and retirement. A terminal failure
    /// is [`SiriusError::Execution`], including cancellation before a query window opened.
    pub fn wait(&mut self) -> Result<(), SiriusError> {
        let status = self.inner.0.pin_mut().wait().map_err(SiriusError::Engine)?;
        if status == ExecutionStatus::Success {
            return Ok(());
        }
        Err(SiriusError::execution(
            status,
            self.inner.0.execution_error().as_bytes(),
        ))
    }

    /// The rows after a successful `run` or `wait`, collected eagerly. Callable
    /// once; fails on an intermediate fragment.
    pub fn result_to_arrow(&mut self) -> Result<SubstraitResult, SiriusError> {
        let mut stream = FFI_ArrowArrayStream::empty();
        let out_stream_addr = std::ptr::addr_of_mut!(stream) as usize;
        // SAFETY: `out_stream_addr` is the address of `stream`, a live, writable
        // `FFI_ArrowArrayStream` owned by this stack frame for the call's duration.
        unsafe {
            self.inner
                .0
                .pin_mut()
                .result_to_arrow(out_stream_addr)
                .map_err(SiriusError::Engine)?;
        }
        // The fragment owns the idle connection throughout conversion.
        collect_arrow_stream(stream)
    }

    /// Batches parked on output stream `stream_id`; 0 before `build`.
    pub fn output_batch_count(&self, stream_id: u64) -> Result<usize, SiriusError> {
        self.inner
            .0
            .output_batch_count(stream_id)
            .map_err(SiriusError::Engine)
    }

    /// Rows parked on output stream `stream_id`, without draining it.
    pub fn output_row_count(&self, stream_id: u64) -> Result<u64, SiriusError> {
        self.inner
            .0
            .output_row_count(stream_id)
            .map_err(SiriusError::Engine)
    }

    /// DuckDB type names of the output columns of an intermediate fragment, in the form
    /// `declare_input_column` accepts.
    pub fn output_types(&self) -> Result<Vec<String>, SiriusError> {
        let types = self.inner.0.output_types().map_err(SiriusError::Engine)?;
        Ok(types
            .iter()
            .map(|ty| ty.to_string_lossy().into_owned())
            .collect())
    }
}

/// Error of an execution through [`SiriusContext`] or [`Fragment`].
#[derive(Debug)]
#[non_exhaustive]
pub enum SiriusError {
    /// Failed to bound the offset between host and engine monotonic clocks.
    ClockSampling,
    /// A C++ exception reported by the engine.
    Engine(Exception),
    /// Submission failed before the execution was accepted.
    Submission(Exception),
    /// Terminal status of an accepted submission. The diagnostic can be empty.
    Execution {
        status: ExecutionStatus,
        message: String,
    },
    /// The Arrow result stream could not be consumed.
    Arrow(arrow_schema::ArrowError),
    /// The call was refused by this wrapper before the engine was entered.
    InvalidInput(String),
}

impl SiriusError {
    fn execution(status: ExecutionStatus, diagnostic: &[u8]) -> Self {
        // A diagnostic is optional. Avoid an infallible allocation after receiving the status.
        let mut message = String::new();
        if let Ok(text) = std::str::from_utf8(diagnostic)
            && message.try_reserve_exact(text.len()).is_ok()
        {
            message.push_str(text);
        }
        Self::Execution { status, message }
    }
}

impl std::fmt::Display for SiriusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ClockSampling => {
                f.write_str("unable to sample the shared admission clocks reliably")
            }
            Self::Engine(err) => write!(f, "sirius engine error: {err}"),
            Self::Submission(err) => write!(f, "fragment submission rejected: {err}"),
            Self::Execution { status, message } => {
                write!(f, "fragment execution {status:?}")?;
                if !message.is_empty() {
                    write!(f, ": {message}")?;
                }
                Ok(())
            }
            Self::Arrow(err) => write!(f, "arrow result error: {err}"),
            Self::InvalidInput(message) => write!(f, "invalid input: {message}"),
        }
    }
}

impl std::error::Error for SiriusError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Engine(err) | Self::Submission(err) => Some(err),
            Self::Arrow(err) => Some(err),
            Self::ClockSampling | Self::InvalidInput(_) | Self::Execution { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use prost::Message;

    use super::{ExecutionStatus, SiriusContext, SiriusError, SubstraitResult};

    /// The engine keeps process-global GPU state, so at most one context may be
    /// live at a time; context-constructing tests hold this for their duration.
    static GPU_CONTEXT_LOCK: Mutex<()> = Mutex::new(());

    /// Proof-of-life: bring up a real Sirius engine context and drop it. This
    /// links the real Sirius library and exercises the full cxx round-trip +
    /// `initialize()`/teardown. Requires a GPU (construction does GPU bring-up).
    #[test]
    fn constructs_and_drops() {
        let _guard = GPU_CONTEXT_LOCK
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let _ctx = SiriusContext::new().expect("bring up default Sirius context");
    }

    /// Encodes a `local_files` parquet read plan with `names` as the root output names and one
    /// item per `(path, start, length)` — `(0, 0)` meaning the whole file. The shape DuckDB's
    /// Substrait reader resolves to `parquet_scan(<path>)`; a non-zero range is what a compute
    /// node emits for one byte-range split of a distributed scan.
    fn local_files_plan_ranged(items: &[(&str, u64, u64)], names: Vec<String>) -> Vec<u8> {
        use substrait::proto::read_rel::local_files::FileOrFiles;
        use substrait::proto::read_rel::local_files::file_or_files::{
            FileFormat, ParquetReadOptions, PathType,
        };
        use substrait::proto::read_rel::{LocalFiles, ReadType};
        use substrait::proto::{Plan, PlanRel, ReadRel, Rel, RelRoot, plan_rel, rel};

        let read = Rel {
            rel_type: Some(rel::RelType::Read(Box::new(ReadRel {
                read_type: Some(ReadType::LocalFiles(LocalFiles {
                    items: items
                        .iter()
                        .map(|(path, start, length)| FileOrFiles {
                            path_type: Some(PathType::UriFile(path.to_string())),
                            file_format: Some(FileFormat::Parquet(ParquetReadOptions {})),
                            start: *start,
                            length: *length,
                            ..Default::default()
                        })
                        .collect(),
                    ..Default::default()
                })),
                ..Default::default()
            }))),
        };
        Plan {
            relations: vec![PlanRel {
                rel_type: Some(plan_rel::RelType::Root(RelRoot {
                    input: Some(read),
                    names,
                })),
                ..Default::default()
            }],
            ..Default::default()
        }
        .encode_to_vec()
    }

    /// Encodes a single-file whole-file `local_files` parquet read plan.
    fn local_files_plan(path: &str, names: Vec<String>) -> Vec<u8> {
        local_files_plan_ranged(&[(path, 0, 0)], names)
    }

    /// Writes a `(id BIGINT, name VARCHAR)` parquet with `rows` rows split into row groups of
    /// `rows_per_group`, so byte ranges of one file can own different row groups.
    fn write_multi_row_group_parquet(path: &Path, rows: i64, rows_per_group: usize) {
        use parquet::file::properties::WriterProperties;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let ids: ArrayRef = Arc::new(Int64Array::from((0..rows).collect::<Vec<_>>()));
        let names: ArrayRef = Arc::new(StringArray::from(
            (0..rows).map(|i| format!("n{i}")).collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(schema.clone(), vec![ids, names]).unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(rows_per_group))
            .build();
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    /// Sorted `(id, name)` rows of a result, independent of batch boundaries.
    fn rows(result: &SubstraitResult) -> Vec<(i64, String)> {
        let mut rows = Vec::new();
        for batch in &result.batches {
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id column");
            let names = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("name column");
            for i in 0..batch.num_rows() {
                rows.push((ids.value(i), names.value(i).to_string()));
            }
        }
        rows.sort();
        rows
    }

    #[test]
    fn terminal_status_survives_missing_diagnostics() {
        for status in [
            ExecutionStatus::Cancelled,
            ExecutionStatus::AllocationFailure,
            ExecutionStatus::SourceError,
            ExecutionStatus::Failed,
        ] {
            for diagnostic in [b"".as_slice(), &[0xff]] {
                let error = SiriusError::execution(status, diagnostic);
                assert!(
                    matches!(error, SiriusError::Execution { status: actual, message }
                    if actual == status && message.is_empty())
                );
            }
        }
    }

    #[test]
    fn shared_lifecycle_does_not_need_the_context_lock() {
        use super::{ActivateState, AttemptKey, BuildState};
        let _guard = GPU_CONTEXT_LOCK
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shared.parquet");
        write_multi_row_group_parquet(&path, 100, 50);
        let plan = local_files_plan(path.to_str().unwrap(), vec!["id".into(), "name".into()]);
        let ctx = SiriusContext::new().unwrap();
        let locked = ctx.engine.lock();
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel();
            let context = &ctx;
            let worker = scope.spawn(move || {
                let key = AttemptKey {
                    query_hi: u64::MAX,
                    query_lo: 12,
                    attempt: 4,
                };
                let attempt = context.shared_attempt(key, None).unwrap();
                let mut f = attempt.fragment(9).unwrap();
                let control = f.execution_control().unwrap();
                assert_eq!(f.prepare_shared(&plan).unwrap(), BuildState::Built);
                f.submit_parked().unwrap();
                let version = control.version();
                assert_eq!(
                    control.try_activate().unwrap(),
                    ActivateState::PendingAdmission
                );
                attempt.admit().unwrap();
                control.wait_for_change(version).unwrap();
                assert_eq!(control.try_activate().unwrap(), ActivateState::Activated);
                f.wait().unwrap();
                attempt.finish().unwrap();
                tx.send(()).unwrap();
                f
            });
            let completed = rx.recv_timeout(std::time::Duration::from_secs(15));
            drop(locked);
            let mut f = worker.join().unwrap();
            completed.expect("shared lifecycle blocked on the primary connection");
            assert_eq!(rows(&f.result_to_arrow().unwrap()).len(), 100);
        });
    }

    #[test]
    fn async_wait_cancel_and_drop_do_not_need_the_context_lock() {
        let _guard = GPU_CONTEXT_LOCK
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("async.parquet");
        write_multi_row_group_parquet(&path, 100, 50);
        let plan = local_files_plan(path.to_str().unwrap(), vec!["id".into(), "name".into()]);
        let ctx = SiriusContext::new().unwrap();
        let mut first = ctx.fragment().unwrap();
        let mut sibling = ctx.fragment().unwrap();
        let mut abandoned = ctx.fragment().unwrap();
        first.build(&plan).unwrap();
        sibling.build(&plan).unwrap();
        abandoned.build(&plan).unwrap();

        // Force contention independently of GPU speed. Release the mutex before joining even
        // on timeout, so a lock regression fails this test instead of hanging the test process.
        let locked = ctx.engine.lock();
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let stop = first.start().unwrap();
            let waiter = std::thread::spawn(move || first.wait());
            let stale = abandoned.start().unwrap();
            drop(abandoned);
            stale.cancel();
            let live = sibling.start().unwrap();
            stop.cancel();
            match waiter.join().unwrap() {
                Ok(())
                | Err(SiriusError::Execution {
                    status: ExecutionStatus::Cancelled,
                    ..
                }) => {}
                other => panic!("unexpected execution outcome: {other:?}"),
            }
            sibling.wait().unwrap();
            drop(live);
            tx.send(()).unwrap();
            sibling
        });
        let completed = rx.recv_timeout(std::time::Duration::from_secs(15));
        drop(locked);
        let mut sibling = worker.join().unwrap();
        completed.expect("start, wait, cancel and drop should finish with the context locked");
        assert_eq!(rows(&sibling.result_to_arrow().unwrap()).len(), 100);
    }

    /// End-to-end: execute a `local_files` parquet plan on the GPU and read the
    /// result rows back over the Arrow C Data Interface. Requires a GPU.
    #[test]
    fn executes_local_files_plan_on_gpu() {
        let _guard = GPU_CONTEXT_LOCK
            .lock()
            .unwrap_or_else(|err| err.into_inner());

        // Write a tiny parquet fixture.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("users.parquet");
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

        // Execute twice on one context to verify standalone query state is reset,
        // then drop it before inspecting the returned owned results.
        let results = {
            let mut ctx = SiriusContext::new().expect("bring up sirius context");
            vec![
                ctx.execute_substrait_result(&plan)
                    .expect("execute first substrait plan"),
                ctx.execute_substrait_result(&plan)
                    .expect("execute second substrait plan"),
            ]
        };

        for result in results {
            assert_eq!(result.schema.fields().len(), 2);
            assert_eq!(result.schema.field(0).name(), "id");
            assert_eq!(result.schema.field(1).name(), "name");
            let total_rows: usize = result.batches.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(total_rows, 3, "expected 3 rows from the parquet fixture");
        }
    }

    /// Byte-range splits of one parquet file must read every row exactly once: each split
    /// yields a disjoint subset, their union is the whole file, and one plan carrying both
    /// splits as separate LocalFiles items equals the whole-file plan. Requires a GPU.
    #[test]
    fn byte_range_splits_read_every_row_exactly_once() {
        let _guard = GPU_CONTEXT_LOCK
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("many.parquet");
        // 30k rows in ~6 row groups: big enough that both halves hold data pages.
        write_multi_row_group_parquet(&path, 30000, 5000);
        let file_size = std::fs::metadata(&path).unwrap().len();
        let half = file_size / 2;
        let p = path.to_str().unwrap();
        let names = || vec!["id".to_string(), "name".to_string()];

        let mut ctx = SiriusContext::new().expect("bring up sirius context");
        let whole = ctx
            .execute_substrait_result(&local_files_plan(p, names()))
            .expect("whole-file plan");
        let left = ctx
            .execute_substrait_result(&local_files_plan_ranged(&[(p, 0, half)], names()))
            .expect("left split plan");
        let right = ctx
            .execute_substrait_result(&local_files_plan_ranged(
                &[(p, half, file_size - half)],
                names(),
            ))
            .expect("right split plan");

        let whole_rows = rows(&whole);
        let left_rows = rows(&left);
        let right_rows = rows(&right);
        assert_eq!(whole_rows.len(), 30000);
        assert!(!left_rows.is_empty(), "left split must own row groups");
        assert!(!right_rows.is_empty(), "right split must own row groups");
        let mut union = left_rows.clone();
        union.extend(right_rows.iter().cloned());
        union.sort();
        assert_eq!(
            union, whole_rows,
            "splits must partition the file: no duplication, no loss"
        );

        // Both splits in ONE plan (two LocalFiles items for the same path) also equal the
        // whole file — the multi-range-per-instance shape a CN emits when the FE co-locates
        // two splits of one file.
        let both = ctx
            .execute_substrait_result(&local_files_plan_ranged(
                &[(p, 0, half), (p, half, file_size - half)],
                names(),
            ))
            .expect("two-splits-one-plan");
        assert_eq!(rows(&both), whole_rows);

        // An empty split (range inside one row group) is a valid empty result, not an error.
        let empty = ctx
            .execute_substrait_result(&local_files_plan_ranged(&[(p, 10, 5)], names()))
            .expect("empty split plan");
        assert_eq!(rows(&empty).len(), 0);
    }

    /// A missing config file is rejected before any GPU work (`load_from_file`
    /// throws first), so this exercises the fallible config path and the cxx
    /// exception round-trip without needing a GPU.
    #[test]
    fn missing_config_file_is_an_error() {
        let result = SiriusContext::from_config_file(Path::new(
            "/nonexistent/sirius-config-does-not-exist.yaml",
        ));
        assert!(result.is_err(), "missing config file should fail bring-up");
    }
}
