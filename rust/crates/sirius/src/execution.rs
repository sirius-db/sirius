//! Prepare and execute plans through the public C ABI.

use crate::{ContextConfig, Plan};
use sirius_sys::{
    c_api,
    handles::{Error, execution as native},
};

pub use native::{ExecutionReport, RecordBatch};
/// An independently owned Arrow result schema.
pub type ArrowSchemaRef = native::SchemaRef;

/// A preparation, submission, or terminal execution failure.
///
/// Errors own their best-effort diagnostic text, which may be empty. Submission
/// errors are returned by [`PreparedPlan::start`]; admission, file-open, and query
/// failures are returned by [`BatchReader::next_batch`] and [`Execution::wait`].
/// A failed materialized query exposes no partial batches.
#[derive(Debug)]
#[non_exhaustive]
pub enum ExecutionError {
    /// Invalid native argument.
    InvalidArgument(String),
    /// Hardware discovery, resource allocation, or engine initialization failed.
    ContextInitialization(String),
    /// The plan contains an unsupported operator, expression, or source.
    Unsupported(String),
    /// A plan resource could not be bound.
    BindingMismatch(String),
    /// A checked Parquet file is unreadable or does not match the declared schema.
    SourceMismatch(String),
    /// Native allocation failed.
    AllocationFailure(String),
    /// Cancellation was the terminal cause of failure.
    Cancelled(String),
    /// An internal engine failure or an invalid exported Arrow result.
    Internal(String),
    /// A status introduced by a newer library or otherwise unrecognized here.
    Unexpected {
        /// Numeric status from the C ABI.
        status: u32,
        /// Native diagnostic, or an empty string when unavailable.
        message: String,
    },
}

impl From<Error> for ExecutionError {
    fn from(error: Error) -> Self {
        Self::from_status(error.status, error.message)
    }
}

impl ExecutionError {
    fn from_status(status: u32, message: String) -> Self {
        match status {
            c_api::SIRIUS_INVALID_ARGUMENT => Self::InvalidArgument(message),
            c_api::SIRIUS_CONTEXT_INITIALIZATION => Self::ContextInitialization(message),
            c_api::SIRIUS_UNSUPPORTED => Self::Unsupported(message),
            c_api::SIRIUS_BINDING_MISMATCH => Self::BindingMismatch(message),
            c_api::SIRIUS_SOURCE_MISMATCH => Self::SourceMismatch(message),
            c_api::SIRIUS_ALLOCATION_FAILURE => Self::AllocationFailure(message),
            c_api::SIRIUS_CANCELLED => Self::Cancelled(message),
            c_api::SIRIUS_INTERNAL_ERROR => Self::Internal(message),
            status => Self::Unexpected { status, message },
        }
    }
}

impl std::fmt::Display for ExecutionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (category, message) = match self {
            Self::InvalidArgument(s) => ("invalid execution argument", s),
            Self::ContextInitialization(s) => ("engine initialization failed", s),
            Self::Unsupported(s) => ("unsupported plan", s),
            Self::BindingMismatch(s) => ("binding mismatch", s),
            Self::SourceMismatch(s) => ("source mismatch", s),
            Self::AllocationFailure(s) => ("allocation failed", s),
            Self::Cancelled(s) => ("execution cancelled", s),
            Self::Internal(s) => ("internal execution error", s),
            Self::Unexpected { status, message } => {
                write!(f, "Sirius status {status}")?;
                return if message.is_empty() {
                    Ok(())
                } else {
                    write!(f, ": {message}")
                };
            }
        };
        if message.is_empty() {
            f.write_str(category)
        } else {
            f.write_str(message)
        }
    }
}
impl std::error::Error for ExecutionError {}

/// Execution placement. The local runtime selects GPUs at admission, respecting
/// the context's GPU policy and `gpus_per_query` cap.
#[derive(Debug, Clone, Copy, Default)]
pub struct Bindings {
    _private: (),
}

impl Bindings {
    /// Select the context's local runtime. This creates no engine resources.
    pub const fn local() -> Self {
        Self { _private: () }
    }
}

/// When a bound Parquet file is checked against the plan's schema.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SourceCheck {
    /// Check when execution opens the file (the default).
    #[default]
    AtOpen,
    /// Also check every bound file's footer during preparation. Execution checks
    /// again at open; successful preparation does not freeze the source file.
    AtPrepare,
}

/// Delivery policy for the named local output terminal.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum OutputDelivery {
    /// Materialize host Arrow batches and return a reader (the default).
    #[default]
    MaterializedHostArrow,
    /// Skip host conversion and return only the execution report, including counts.
    Discard,
}

/// Source validation and output delivery for one preparation.
#[derive(Debug, Clone, Copy, Default)]
pub struct PrepareOptions {
    source_check: SourceCheck,
    output_delivery: OutputDelivery,
}

impl PrepareOptions {
    /// Choose host Arrow materialization or discard delivery before starting.
    #[must_use]
    pub const fn with_output_delivery(mut self, delivery: OutputDelivery) -> Self {
        self.output_delivery = delivery;
        self
    }

    /// Return these options with the given source-check policy.
    ///
    /// ```
    /// use sirius::{PrepareOptions, SourceCheck};
    /// let options = PrepareOptions::default().with_source_check(SourceCheck::AtPrepare);
    /// ```
    #[must_use]
    pub const fn with_source_check(mut self, check: SourceCheck) -> Self {
        self.source_check = check;
        self
    }
}

/// An initialized Sirius engine, created from validated configuration.
///
/// Only one engine per process is supported, including engines created by DuckDB
/// or `sirius-ffi`. Overlapping creation returns [`ExecutionError::ContextInitialization`],
/// including during initialization and teardown. Before creating another, drop
/// this context and all prepared plans, executions, and readers, including readers
/// at end of output. Native
/// child handles retain the engine independently. Exported [`RecordBatch`] values
/// and [`ArrowSchemaRef`] values can outlive engine shutdown.
///
/// This type can move between threads but cannot be shared concurrently. Dropping
/// the last engine owner shuts down on the releasing thread and may block. An
/// unrecoverable shutdown or initialization rollback failure terminates the process.
/// Forking with an active engine is unsupported.
///
/// CUDA/NVTX initialization persists even after failed creation. Keep NVTX injection
/// settings unchanged for the process lifetime. Changing
/// `sirius.executor.downgrade.copy_chunk_bytes` after successful creation is unsupported.
/// Spill-compression defaults persist until the next initialization replaces them.
#[derive(Debug)]
pub struct Context {
    inner: native::Context,
}

impl Context {
    /// Initialize GPU resources and engine services from a configuration snapshot.
    /// The configuration may be dropped after this call.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::ContextInitialization`] if another engine is active,
    /// initializing, or shutting down, or for hardware/resource initialization failures.
    /// Failed initialization releases the engine slot after rollback completes.
    /// Returns [`ExecutionError::AllocationFailure`] if allocation fails.
    ///
    /// # Panics
    ///
    /// Panics if the native library reports success with a null context handle.
    /// Debug builds also panic if it returns a handle on failure.
    pub fn create(config: &ContextConfig) -> Result<Self, ExecutionError> {
        Ok(Self {
            inner: native::Context::create(&config.inner)?,
        })
    }

    /// Bind a plan using the default [`SourceCheck::AtOpen`] policy.
    ///
    /// Requires a named [`crate::PlanNode::output`] terminal at the root, over a
    /// local Parquet scan with supported filters. Preparation
    /// resolves relative paths against the working directory, checks engine support,
    /// and binds expressions. It does not build operators or admit the query. S3
    /// execution is unsupported. The prepared plan retains its plan and engine.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError`] for unsupported plans, binding failures, allocation
    /// failures, or internal errors. See [`Self::prepare_with`] for eager file checks.
    ///
    /// # Panics
    ///
    /// Panics if the native library reports success with a null handle. Debug builds
    /// also panic if a native factory returns a handle on failure.
    pub fn prepare(
        &mut self,
        plan: &Plan,
        bindings: Bindings,
    ) -> Result<PreparedPlan, ExecutionError> {
        self.prepare_with(plan, bindings, PrepareOptions::default())
    }

    /// Bind a plan with explicit validation options. With [`SourceCheck::AtPrepare`],
    /// reads each bound file's footer and verifies its schema; a required plan field
    /// must be REQUIRED in the file. Every file is checked again at execution open.
    /// Predicates expanding beyond 100,000 expression nodes are unsupported.
    ///
    /// # Errors
    ///
    /// Returns the errors from [`Self::prepare`], plus [`ExecutionError::SourceMismatch`]
    /// for an unreadable or incompatible file checked during preparation.
    ///
    /// # Panics
    ///
    /// Panics for a native factory contract violation, as described in [`Self::prepare`].
    pub fn prepare_with(
        &mut self,
        plan: &Plan,
        _bindings: Bindings,
        options: PrepareOptions,
    ) -> Result<PreparedPlan, ExecutionError> {
        let bindings = native::Bindings::local()?;
        let options = native::PrepareOptions::new(
            match options.source_check {
                SourceCheck::AtOpen => c_api::SIRIUS_SOURCE_CHECK_AT_OPEN,
                SourceCheck::AtPrepare => c_api::SIRIUS_SOURCE_CHECK_AT_PREPARE,
            },
            match options.output_delivery {
                OutputDelivery::MaterializedHostArrow => {
                    c_api::SIRIUS_OUTPUT_MATERIALIZED_HOST_ARROW
                }
                OutputDelivery::Discard => c_api::SIRIUS_OUTPUT_DISCARD,
            },
        )?;
        Ok(PreparedPlan {
            inner: self
                .inner
                .prepare_with(plan.0.as_native(), &bindings, &options)?,
        })
    }
}

/// A single-use plan bound to an engine. May move between threads, but cannot be
/// shared concurrently. Dropping it releases its plan and engine references.
///
/// Starting consumes the plan, including on failure:
///
/// ```compile_fail
/// fn start_twice(plan: sirius::PreparedPlan) {
///     let _ = plan.start();
///     let _ = plan.start(); // The plan has already been consumed.
/// }
/// ```
#[derive(Debug)]
pub struct PreparedPlan {
    inner: native::PreparedPlan,
}

impl PreparedPlan {
    /// Return an independently owned reference to the immutable prepared plan.
    ///
    /// # Panics
    ///
    /// Panics if the native prepared handle has no plan.
    pub fn plan(&self) -> Plan {
        Plan(self.inner.plan().into())
    }

    /// Consume this prepared plan, build operators synchronously, and dispatch
    /// execution using the delivery selected in [`PrepareOptions`]. Materialized
    /// delivery returns one host reader across admitted GPUs with an immediately
    /// available schema and unspecified row order. Discard delivery returns no reader.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError`] for lowering, dispatch, allocation, or Arrow
    /// schema import failures. The prepared plan is consumed even on failure.
    /// Admission, source, and query failures surface during reading or waiting.
    /// On schema import failure the started execution is cancelled and retired.
    ///
    /// # Panics
    ///
    /// Panics if a successful native start omits its execution handle.
    pub fn start(self) -> Result<StartedExecution, ExecutionError> {
        let (execution, reader) = self.inner.start()?;
        Ok(StartedExecution {
            execution: Execution { inner: execution },
            reader: reader.map(|inner| BatchReader { inner }),
        })
    }
}

/// Independent control and result handles returned by [`PreparedPlan::start`].
/// Destructure this value to move its execution and reader to separate threads.
#[derive(Debug)]
#[must_use = "dropping the execution requests cancellation and waits for retirement"]
pub struct StartedExecution {
    /// Query control. Dropping it requests cancellation and waits for retirement.
    pub execution: Execution,
    /// Materialized host output, or `None` for [`OutputDelivery::Discard`].
    /// Dropping a reader discards output while the query continues.
    pub reader: Option<BatchReader>,
}

/// A running query. May move between threads but cannot be shared concurrently.
/// Dropping it requests cancellation and blocks until safe retirement. The reader
/// is independent; keep this handle alive or call [`Self::wait`] to finish the query.
///
/// ```compile_fail
/// fn wait_twice(execution: sirius::Execution) {
///     let _ = execution.wait();
///     let _ = execution.wait(); // The execution has already been consumed.
/// }
/// ```
#[derive(Debug)]
#[must_use = "dropping an execution requests cancellation and waits for retirement"]
pub struct Execution {
    inner: native::Execution,
}

impl Execution {
    /// Consume this handle and block until the query finishes and retires.
    /// Returns sink counts even if output was skipped or its reader was dropped.
    /// The independent reader can still be used after this call, including on error.
    ///
    /// # Errors
    ///
    /// Returns the terminal [`ExecutionError`], including admission, source, or
    /// query failures and [`ExecutionError::Cancelled`] when cancellation is the
    /// terminal cause. This handle is consumed on both success and failure.
    ///
    /// # Panics
    ///
    /// Panics if a successful native wait omits its report or output name.
    pub fn wait(self) -> Result<ExecutionReport, ExecutionError> {
        Ok(self.inner.wait()?)
    }
}

/// One host result combining all admitted GPUs. May move between threads but
/// cannot be shared concurrently. Dropping it frees unread batches and stops
/// further host conversion while execution continues. Even after EOF, the reader
/// retains the engine until dropped.
///
/// A reader cannot be shared concurrently:
///
/// ```compile_fail
/// fn require_sync<T: Sync>() {}
/// require_sync::<sirius::BatchReader>();
/// ```
#[derive(Debug)]
pub struct BatchReader {
    inner: native::BatchReader,
}

impl BatchReader {
    /// Clone the result schema without waiting for query completion. The schema
    /// can outlive this reader and engine shutdown.
    pub fn schema(&self) -> ArrowSchemaRef {
        self.inner.schema()
    }

    /// Block until execution retires and return the next batch, or `None` at end
    /// of output. Repeated reads after EOF return `None`. Buffers are imported
    /// through the Arrow C Data Interface without copying; each returned batch
    /// owns its host buffers and can outlive every engine handle.
    ///
    /// This version materializes the full result before delivering batches.
    /// It does not guarantee row order across GPUs.
    ///
    /// # Errors
    ///
    /// Failed queries expose no partial output. Reads return the same terminal
    /// native error as [`Execution::wait`], including on repeated reads. Invalid
    /// Arrow exports return [`ExecutionError::Internal`].
    pub fn next_batch(&mut self) -> Result<Option<RecordBatch>, ExecutionError> {
        Ok(self.inner.next_batch()?)
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;

    #[test]
    fn execution_owners_can_move_between_threads() {
        fn send<T: Send>() {}
        send::<Context>();
        send::<PreparedPlan>();
        send::<Execution>();
        send::<BatchReader>();
        send::<RecordBatch>();
        send::<ExecutionError>();
    }

    #[test]
    fn errors_preserve_categories_and_diagnostics() {
        for (status, fallback) in [
            (c_api::SIRIUS_INVALID_ARGUMENT, "invalid execution argument"),
            (
                c_api::SIRIUS_CONTEXT_INITIALIZATION,
                "engine initialization failed",
            ),
            (c_api::SIRIUS_UNSUPPORTED, "unsupported plan"),
            (c_api::SIRIUS_BINDING_MISMATCH, "binding mismatch"),
            (c_api::SIRIUS_SOURCE_MISMATCH, "source mismatch"),
            (c_api::SIRIUS_ALLOCATION_FAILURE, "allocation failed"),
            (c_api::SIRIUS_CANCELLED, "execution cancelled"),
            (c_api::SIRIUS_INTERNAL_ERROR, "internal execution error"),
            (999, "Sirius status 999"),
        ] {
            assert_eq!(
                ExecutionError::from_status(status, String::new()).to_string(),
                fallback
            );
            let error = ExecutionError::from_status(status, "native diagnostic".into());
            assert!(error.to_string().ends_with("native diagnostic"));
            if status == 999 {
                assert!(matches!(
                    error,
                    ExecutionError::Unexpected { status: 999, .. }
                ));
            }
        }
        assert!(matches!(
            ExecutionError::from_status(c_api::SIRIUS_CANCELLED, String::new()),
            ExecutionError::Cancelled(_)
        ));
    }
}
