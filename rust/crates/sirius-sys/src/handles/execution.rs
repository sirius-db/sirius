//! Owning execution handles for the public C ABI, with host Arrow import.
//!
//! Single-use operations consume their owner even on failure. Contexts, prepared
//! plans, executions, and readers are `Send`, but not `Sync`: one caller at a time
//! may use each handle. Native children retain the engine independently.

use super::{ConfigHandle, Error, checked, factory, plan::Plan};
use crate::c_api;
use arrow_array::{
    StructArray,
    ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi},
    ffi_stream::FFI_ArrowArrayStream,
};
use std::{
    ffi::CStr,
    ptr::{self, NonNull},
    sync::Arc,
};

pub use arrow_array::RecordBatch;
pub use arrow_schema::SchemaRef;

// These handles permit transfer and destruction on another thread. NonNull keeps
// them !Sync; there is deliberately no cloning or shared raw-pointer accessor.
macro_rules! owner {
    ($(#[$attr:meta])* $visibility:vis $name:ident, $raw:ty, $destroy:path) => {
        $(#[$attr])*
        #[derive(Debug)]
        $visibility struct $name(NonNull<$raw>);
        impl Drop for $name {
            fn drop(&mut self) {
                // SAFETY: this owner releases exactly one live native handle.
                unsafe { $destroy(self.0.as_ptr()) }
            }
        }
        // SAFETY: the C API permits transferring and destroying this handle on
        // another thread. Methods never expose its pointer or allow concurrent use.
        unsafe impl Send for $name {}
    };
}

owner!(
    /// An initialized engine. Other handles may keep it alive after this owner is dropped.
    pub Context, c_api::sirius_context, c_api::sirius_context_destroy
);
owner!(
    /// Immutable local execution placement.
    pub Bindings, c_api::sirius_bindings, c_api::sirius_bindings_destroy
);
owner!(
    /// Immutable source-check options for preparation.
    pub PrepareOptions, c_api::sirius_prepare_options, c_api::sirius_prepare_options_destroy
);
owner!(
    /// A single-use prepared plan retaining both its plan and engine.
    pub PreparedPlan, c_api::sirius_prepared_plan, c_api::sirius_prepared_plan_destroy
);
owner!(
    /// A running query. Dropping it cancels and waits for safe retirement.
    pub Execution, c_api::sirius_execution, c_api::sirius_execution_destroy
);
impl Bindings {
    /// Select GPUs through the context's local runtime when execution starts.
    pub fn local() -> Result<Self, Error> {
        // SAFETY: factory supplies exclusive, empty output slots.
        factory(|out, error| unsafe { c_api::sirius_bindings_local(out, error) }).map(Self)
    }
}

impl PrepareOptions {
    /// Create source-check options using the C ABI's source-check constants.
    pub fn new(source_check: u32) -> Result<Self, Error> {
        // SAFETY: factory supplies exclusive outputs; C validates the numeric option.
        factory(|out, error| unsafe {
            c_api::sirius_prepare_options_create(source_check, out, error)
        })
        .map(Self)
    }
}

impl Context {
    /// Initialize an engine. Only one engine per process, across all integrations,
    /// is supported. Drop all engine-owning handles before constructing another.
    pub fn create(config: &ConfigHandle) -> Result<Self, Error> {
        // SAFETY: config remains live; factory supplies exclusive output slots.
        factory(|out, error| unsafe { c_api::sirius_context_create(config.0.as_ptr(), out, error) })
            .map(Self)
    }

    /// Bind a plan. All inputs are borrowed for this call; the result retains
    /// the native plan and engine independently of these input handles.
    pub fn prepare_with(
        &mut self,
        plan: &Plan,
        bindings: &Bindings,
        options: &PrepareOptions,
    ) -> Result<PreparedPlan, Error> {
        // SAFETY: every borrowed handle remains live and factory owns the outputs.
        factory(|out, error| unsafe {
            c_api::sirius_context_prepare_with(
                self.0.as_ptr(),
                plan.0.as_ptr(),
                bindings.0.as_ptr(),
                options.0.as_ptr(),
                out,
                error,
            )
        })
        .map(PreparedPlan)
    }
}

/// Counts of rows and nonempty batches reaching the successful result sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionReport {
    /// Number of output rows, including count-only execution.
    pub rows: u64,
    /// Number of nonempty result batches, including count-only execution.
    pub batches: u64,
}

impl PreparedPlan {
    /// Retain the immutable plan as prepared. It may outlive this handle.
    pub fn plan(&self) -> Plan {
        // SAFETY: self owns a live prepared plan; C returns a new owning plan reference.
        let plan = unsafe { c_api::sirius_prepared_plan_plan(self.0.as_ptr()) };
        Plan(NonNull::new(plan).expect("Sirius prepared plan has no plan"))
    }

    fn start_raw(self, materialize: bool) -> Result<(Execution, FFI_ArrowArrayStream), Error> {
        // Keep local RAII owners for every output and for a handle not consumed
        // by a failed validation. C clears the input after successful validation.
        let mut prepared = self.0.as_ptr();
        std::mem::forget(self);
        let mut execution = ptr::null_mut();
        let mut stream = FFI_ArrowArrayStream::empty();
        // SAFETY: prepared is uniquely owned, outputs are empty and exclusive.
        let result = checked(|error| unsafe {
            c_api::sirius_prepared_plan_start(
                &mut prepared,
                &mut execution,
                if materialize {
                    (&mut stream as *mut FFI_ArrowArrayStream).cast()
                } else {
                    ptr::null_mut()
                },
                error,
            )
        });
        let _unconsumed = NonNull::new(prepared).map(PreparedPlan);
        let execution = NonNull::new(execution).map(Execution);
        result?;
        Ok((
            execution.expect("Sirius start succeeded without execution"),
            stream,
        ))
    }

    /// Consume this plan, build operators, and dispatch with one materialized
    /// host reader. Admission and query failures surface when reading or waiting.
    pub fn start(self) -> Result<(Execution, BatchReader), Error> {
        let (execution, stream) = self.start_raw(true)?;
        let reader = BatchReader::new(stream)?;
        Ok((execution, reader))
    }

    /// Dispatch without materializing host output. Counts remain available from wait.
    pub fn start_count_only(self) -> Result<Execution, Error> {
        self.start_raw(false).map(|(execution, _)| execution)
    }
}

impl Execution {
    /// Consume this execution, block until retirement, and return counts or its
    /// terminal failure. Waiting does not consume the independent output reader.
    pub fn wait(self) -> Result<ExecutionReport, Error> {
        let mut execution = self.0.as_ptr();
        std::mem::forget(self);
        let mut report = c_api::sirius_execution_report {
            rows: 0,
            batches: 0,
        };
        // SAFETY: the input is uniquely owned; C consumes it after validation.
        // The report and diagnostic slots are exclusive and writable.
        let result = checked(|error| unsafe {
            c_api::sirius_execution_wait(&mut execution, &mut report, error)
        });
        let _unconsumed = NonNull::new(execution).map(Execution);
        result?;
        Ok(ExecutionReport {
            rows: report.rows,
            batches: report.batches,
        })
    }
}

fn arrow_error(error: arrow_schema::ArrowError) -> Error {
    Error {
        status: c_api::SIRIUS_INTERNAL_ERROR,
        message: format!("invalid Arrow result: {error}"),
    }
}

// The Sirius Arrow stream returns errno and borrows its diagnostic until the next call.
fn check_stream(stream: &mut FFI_ArrowArrayStream, errno: i32) -> Result<(), Error> {
    if errno == 0 {
        return Ok(());
    }
    // SAFETY: the stream is live and exclusively borrowed. Copy the optional
    // NUL-terminated diagnostic before another callback can invalidate it.
    let message = unsafe {
        let diagnostic = stream
            .get_last_error()
            .and_then(|get| NonNull::new(get(stream).cast_mut()));
        diagnostic.map(|s| CStr::from_ptr(s.as_ptr()).to_string_lossy().into_owned())
    }
    .unwrap_or_else(|| std::io::Error::from_raw_os_error(errno).to_string());
    let status = match errno {
        libc::ECANCELED => c_api::SIRIUS_CANCELLED,
        libc::ENOMEM => c_api::SIRIUS_ALLOCATION_FAILURE,
        libc::EIO => c_api::SIRIUS_SOURCE_MISMATCH,
        libc::EINVAL => c_api::SIRIUS_INVALID_ARGUMENT,
        _ => c_api::SIRIUS_INTERNAL_ERROR,
    };
    Err(Error { status, message })
}

/// One materialized host output. Owns its schema and retains the engine even at
/// end of output. Dropping it discards unread output without cancelling execution.
pub struct BatchReader {
    stream: FFI_ArrowArrayStream,
    schema: FFI_ArrowSchema,
    schema_ref: SchemaRef,
}

impl std::fmt::Debug for BatchReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchReader")
            .field("schema", &self.schema_ref)
            .finish_non_exhaustive()
    }
}

impl BatchReader {
    fn new(mut stream: FFI_ArrowArrayStream) -> Result<Self, Error> {
        let mut schema = FFI_ArrowSchema::empty();
        // SAFETY: Sirius initialized the stream and the output is empty. Both
        // Arrow owners release their own resources if schema import fails.
        let status = unsafe { stream.get_schema().unwrap()(&mut stream, &mut schema) };
        check_stream(&mut stream, status)?;
        let schema_ref = Arc::new(arrow_schema::Schema::try_from(&schema).map_err(arrow_error)?);
        Ok(Self {
            stream,
            schema,
            schema_ref,
        })
    }

    /// Return an independently owned schema, available immediately after start.
    pub fn schema(&self) -> SchemaRef {
        self.schema_ref.clone()
    }

    /// Block until retirement and read one owned batch; `None` means end of output.
    /// Batches may outlive the reader and engine. Failed executions return no
    /// batches, and repeated reads preserve the native terminal error.
    pub fn next_batch(&mut self) -> Result<Option<RecordBatch>, Error> {
        let mut array = FFI_ArrowArray::empty();
        // SAFETY: the live stream is exclusively borrowed and the output is empty.
        let status = unsafe { self.stream.get_next().unwrap()(&mut self.stream, &mut array) };
        check_stream(&mut self.stream, status)?;
        if array.is_released() {
            return Ok(None);
        }
        // SAFETY: Sirius exports a valid host struct array matching this schema,
        // with independently owned buffers and relocatable release callbacks.
        // from_ffi takes the array's ownership, releasing it on error or final drop.
        let data = unsafe { from_ffi(array, &self.schema) }.map_err(arrow_error)?;
        let batch = RecordBatch::from(StructArray::from(data));
        batch
            .with_schema(self.schema_ref.clone())
            .map(Some)
            .map_err(arrow_error)
    }
}

// Check the layouts used by the FFI output-pointer casts on every target.
const _: () = {
    assert!(size_of::<FFI_ArrowArrayStream>() == size_of::<c_api::ArrowArrayStream>());
    assert!(align_of::<FFI_ArrowArrayStream>() == align_of::<c_api::ArrowArrayStream>());
    assert!(size_of::<FFI_ArrowArray>() == size_of::<c_api::ArrowArray>());
    assert!(align_of::<FFI_ArrowArray>() == align_of::<c_api::ArrowArray>());
    assert!(size_of::<FFI_ArrowSchema>() == size_of::<c_api::ArrowSchema>());
    assert!(align_of::<FFI_ArrowSchema>() == align_of::<c_api::ArrowSchema>());
};
