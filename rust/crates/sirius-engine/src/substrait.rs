//! Private bridge called by the native public C ABI wrapper.

use sirius_plan_builder::PlanError;
use sirius_substrait::{Error, SubstraitConsumer};
use sirius_sys::c_api as ffi;

/// Native callback that copies diagnostic bytes into an optional error handle.
type ReportError = unsafe extern "C" fn(
    ffi::sirius_status,
    *const u8,
    usize,
    *mut *mut ffi::sirius_error,
) -> ffi::sirius_status;

/// Exposes a translation error through the public C status and diagnostic conventions.
trait NativeError {
    /// Classify the failure even when the caller omits the diagnostic output.
    fn status(&self) -> ffi::sirius_status;
    /// Borrow diagnostic text so reporting an allocation failure requires no Rust allocation.
    fn diagnostic(&self) -> &str;
}

impl NativeError for Error {
    fn status(&self) -> ffi::sirius_status {
        match self {
            Error::Decode(_) | Error::Unsupported(_) => ffi::SIRIUS_INVALID_ARGUMENT,
            Error::Sirius(error) => match error {
                PlanError::InvalidArgument(_) => ffi::SIRIUS_INVALID_ARGUMENT,
                PlanError::AllocationFailure(_) => ffi::SIRIUS_ALLOCATION_FAILURE,
                _ => ffi::SIRIUS_INTERNAL_ERROR,
            },
            _ => ffi::SIRIUS_INTERNAL_ERROR,
        }
    }

    fn diagnostic(&self) -> &str {
        match self {
            Error::Unsupported(message) => message,
            Error::Decode(_) => "Could not decode Substrait protobuf",
            Error::Sirius(
                PlanError::InvalidArgument(message)
                | PlanError::Internal(message)
                | PlanError::AllocationFailure(message)
                | PlanError::Unexpected { message, .. },
            ) if !message.is_empty() => message,
            Error::Sirius(PlanError::AllocationFailure(_)) => "Allocation failed",
            _ => "Substrait plan translation failed",
        }
    }
}

/// Import a serialized plan and transfer one owning reference to `out` on success.
///
/// # Safety
///
/// The native wrapper supplies an exclusive, writable `out` slot and either a null
/// `error` or a separate writable slot. For nonempty input, `data` must point to
/// `size` initialized bytes in a single allocation that stays readable and immutable
/// throughout the call. The callback must accept a null diagnostic slot, copy any
/// message it retains before returning, and return without unwinding.
// SAFETY: the matching native declaration reserves this hidden symbol for the import bridge.
#[unsafe(no_mangle)]
unsafe extern "C" fn sirius_substrait_plan_from_bytes(
    data: *const u8,
    size: usize,
    out: *mut *mut ffi::sirius_plan,
    error: *mut *mut ffi::sirius_error,
    report: ReportError,
) -> ffi::sirius_status {
    let result = std::panic::catch_unwind(|| {
        let plan = if size > SubstraitConsumer::MAX_PLAN_BYTES {
            Err(Error::Unsupported("Substrait plan exceeds 16 MiB"))
        } else {
            let bytes = if size == 0 {
                &[]
            } else {
                // SAFETY: the wrapper rejects null data for nonempty input, size is bounded,
                // and the caller keeps the buffer readable throughout this call.
                unsafe { std::slice::from_raw_parts(data, size) }
            };
            SubstraitConsumer::from_bytes(bytes)
        };
        match plan {
            Ok(plan) => {
                // SAFETY: the wrapper requires an exclusive output slot. The caller adopts
                // the one reference transferred by into_raw.
                unsafe { *out = plan.into_raw() };
                ffi::SIRIUS_SUCCESS
            }
            Err(failure) if error.is_null() => failure.status(),
            Err(failure) => {
                let message = failure.diagnostic();
                // SAFETY: the native callback copies the message before it returns.
                unsafe { report(failure.status(), message.as_ptr(), message.len(), error) }
            }
        }
    });
    result.unwrap_or_else(|payload| {
        // String payloads are safe to drop. A panicking custom destructor could abort this C call.
        if !payload.is::<String>() && !payload.is::<&'static str>() {
            std::mem::forget(payload);
        }
        let message = b"Substrait translation panicked";
        // SAFETY: the callback accepts a null diagnostic slot and the message is static.
        unsafe {
            report(
                ffi::SIRIUS_INTERNAL_ERROR,
                message.as_ptr(),
                message.len(),
                error,
            )
        }
    })
}
