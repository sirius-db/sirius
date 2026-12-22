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
    /// Immutable source-check and output-delivery options for preparation.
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
owner!(
    ReaderHandle,
    c_api::sirius_batch_reader,
    c_api::sirius_batch_reader_destroy
);

owner!(
    ReportHandle,
    c_api::sirius_execution_report,
    c_api::sirius_execution_report_destroy
);

impl Bindings {
    /// Select GPUs through the context's local runtime when execution starts.
    pub fn local() -> Result<Self, Error> {
        // SAFETY: factory supplies exclusive, empty output slots.
        factory(|out, error| unsafe { c_api::sirius_bindings_local(out, error) }).map(Self)
    }
}

impl PrepareOptions {
    /// Create options using the C ABI's source-check and output-delivery constants.
    pub fn new(source_check: u32, delivery: u32) -> Result<Self, Error> {
        // SAFETY: factory supplies exclusive outputs; C validates the numeric option.
        factory(|out, error| unsafe {
            c_api::sirius_prepare_options_create_with_output_delivery(
                source_check,
                delivery,
                out,
                error,
            )
        })
        .map(Self)
    }
}

impl Context {
    /// Initialize an engine. Only one engine per process, across all integrations,
    /// is supported. Overlapping initialization returns `SIRIUS_CONTEXT_INITIALIZATION`.
    /// The native engine retains its exclusive lease through child ownership and teardown.
    /// Drop all engine-owning handles before constructing another.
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionReport {
    /// Name of the plan's output terminal.
    pub output_name: String,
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

    fn start_raw(self) -> Result<(Execution, Option<ReaderHandle>), Error> {
        // Keep local RAII owners for every output and for a handle not consumed
        // by a failed validation. C clears the input after successful validation.
        let mut prepared = self.0.as_ptr();
        std::mem::forget(self);
        let mut execution = ptr::null_mut();
        let mut reader = ptr::null_mut();
        // SAFETY: prepared is uniquely owned, outputs are empty and exclusive.
        let result = checked(|error| unsafe {
            c_api::sirius_prepared_plan_start(&mut prepared, &mut execution, &mut reader, error)
        });
        let _unconsumed = NonNull::new(prepared).map(PreparedPlan);
        let execution = NonNull::new(execution).map(Execution);
        let reader = NonNull::new(reader).map(ReaderHandle);
        result?;
        Ok((
            execution.expect("Sirius start succeeded without execution"),
            reader,
        ))
    }

    /// Consume this plan and dispatch it using its prepared output delivery.
    /// Discard delivery returns no reader; materialized delivery returns one.
    pub fn start(self) -> Result<(Execution, Option<BatchReader>), Error> {
        let (execution, reader) = self.start_raw()?;
        let reader = reader.map(BatchReader::new).transpose()?;
        Ok((execution, reader))
    }
}

impl Execution {
    /// Consume this execution, block until retirement, and return counts or its
    /// terminal failure. Waiting does not consume the independent output reader.
    pub fn wait(self) -> Result<ExecutionReport, Error> {
        let mut execution = self.0.as_ptr();
        std::mem::forget(self);
        let mut report = ptr::null_mut();
        // SAFETY: the input is uniquely owned; C consumes it after validation.
        // The report and diagnostic slots are exclusive and writable.
        let result = checked(|error| unsafe {
            c_api::sirius_execution_wait(&mut execution, &mut report, error)
        });
        let _unconsumed = NonNull::new(execution).map(Execution);
        let report = NonNull::new(report).map(ReportHandle);
        result?;
        let report = report.expect("Sirius wait succeeded without a report");
        // SAFETY: report owns a live immutable report throughout inspection. Its
        // non-null, NUL-terminated name is copied before the native owner drops.
        let (output_name, rows, batches) = unsafe {
            let name = c_api::sirius_execution_report_output_name(report.0.as_ptr());
            assert!(!name.is_null(), "Sirius report has no output name");
            (
                CStr::from_ptr(name).to_string_lossy().into_owned(),
                c_api::sirius_execution_report_rows(report.0.as_ptr()),
                c_api::sirius_execution_report_batches(report.0.as_ptr()),
            )
        };
        Ok(ExecutionReport {
            output_name,
            rows,
            batches,
        })
    }
}

fn arrow_error(error: arrow_schema::ArrowError) -> Error {
    Error {
        status: c_api::SIRIUS_INTERNAL_ERROR,
        message: format!("invalid Arrow result: {error}"),
    }
}

/// One materialized host output. Owns its schema and retains the engine even at
/// end of output. Dropping it discards unread output without cancelling execution.
pub struct BatchReader {
    handle: ReaderHandle,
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
    fn new(handle: ReaderHandle) -> Result<Self, Error> {
        let mut schema = FFI_ArrowSchema::empty();
        // SAFETY: Arrow's repr(C) schema matches the public Arrow C Data ABI.
        // The slot is empty and writable. Its Drop releases any exported schema,
        // including on conversion failure; handle remains live throughout.
        checked(|error| unsafe {
            c_api::sirius_batch_reader_get_schema(
                handle.0.as_ptr(),
                (&mut schema as *mut FFI_ArrowSchema).cast(),
                error,
            )
        })?;
        let schema_ref = Arc::new(arrow_schema::Schema::try_from(&schema).map_err(arrow_error)?);
        Ok(Self {
            handle,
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
        // SAFETY: Arrow's repr(C) array matches the public Arrow C Data ABI.
        // self is exclusively borrowed and the output slot is empty and writable.
        checked(|error| unsafe {
            c_api::sirius_batch_reader_next(
                self.handle.0.as_ptr(),
                (&mut array as *mut FFI_ArrowArray).cast(),
                error,
            )
        })?;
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
    assert!(size_of::<FFI_ArrowArray>() == size_of::<c_api::ArrowArray>());
    assert!(align_of::<FFI_ArrowArray>() == align_of::<c_api::ArrowArray>());
    assert!(size_of::<FFI_ArrowSchema>() == size_of::<c_api::ArrowSchema>());
    assert!(align_of::<FFI_ArrowSchema>() == align_of::<c_api::ArrowSchema>());
};
